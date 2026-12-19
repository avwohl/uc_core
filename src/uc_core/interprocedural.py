"""Reachability, inlining and propagation of literal arguments."""

from __future__ import annotations

from . import ast, ast_legacy as lt, _dcfast
from ._const import int_flags, int_value
from .ast_ops import ASSIGN_OPS as _ASSIGN_OPS, _op
from .codegen_helpers import (decl_storage_class, declarator_ident, function_name,
                              function_is_variadic, function_param_names, function_params,
                              iter_var_decls, resolve_type_from_decl)
from .volatility import VolatileInfo


def _ast_has_side_effects(node) -> bool:
    """True if evaluating the expression ``node`` can have a side effect.

    Conservative: any call, ++/--, assignment or statement expression
    counts.  Walks dataclass fields, so it needs no list of node kinds.
    """
    from uc_core._dcfast import fields as _dc_fields, is_dataclass
    if node is None:
        return False
    if isinstance(node, (list, tuple)):
        return any(_ast_has_side_effects(x) for x in node)
    if not is_dataclass(node):
        return False
    if isinstance(node, (ast.Call, ast.CallNoArgs, ast.PostfixOp,
                         ast.StmtExpr)):
        return True
    op = getattr(node, "op", None)
    op = getattr(op, "text", op)
    if isinstance(op, str) and (op in _ASSIGN_OPS or op in ("++", "--")):
        return True
    return any(_ast_has_side_effects(getattr(node, f.name, None))
               for f in _dc_fields(node))


def _ast_writes_names(node, names) -> bool:
    """True if ``node`` assigns, increments or takes the address of a
    variable in ``names`` (the variable itself or a member of it).

    Used by the inliner: substituting the caller's argument for a
    parameter that the body modifies would modify the caller's variable.
    """
    from uc_core._dcfast import fields as _dc_fields, is_dataclass
    if node is None:
        return False
    if isinstance(node, (list, tuple)):
        return any(_ast_writes_names(x, names) for x in node)
    if not is_dataclass(node):
        return False

    def root(e):
        while True:
            if isinstance(e, ast.Identifier):
                return e.name.text
            if isinstance(e, ast.Member):
                e = e.obj
            elif isinstance(e, ast.Cast):
                e = e.expr
            else:
                return None

    op = getattr(node, "op", None)
    op = getattr(op, "text", op)
    if isinstance(op, str):
        if isinstance(node, (ast.UnaryOp, ast.PostfixOp)) and op in (
                "++", "--", "&"):
            if root(node.operand) in names:
                return True
        elif isinstance(node, ast.BinaryOp) and op in _ASSIGN_OPS:
            if root(node.left) in names:
                return True
    return any(_ast_writes_names(getattr(node, f.name, None), names)
               for f in _dc_fields(node))


class CallTransforms:
    """Use the target's call graph, roots, type information and inline budget."""

    def _get_reachable(self, func: str, visited: set[str] | None = None) -> set[str]:
        """Get all functions reachable from func via calls (one edge or
        more, so func is in the result when it can call itself).  A call
        through a pointer, or into a library routine that takes a callback,
        reaches every function whose address is taken."""
        taken = self.address_taken & self.has_body
        result: set[str] = set()
        todo = [func]
        while todo:
            cur = todo.pop()
            nxt = set(self.call_graph.get(cur, ()))
            if self.indirect_call_sigs.get(cur):
                nxt |= taken
            for callee in nxt:
                if callee not in result:
                    result.add(callee)
                    todo.append(callee)
        return result

    def is_recursive(self, func: str) -> bool:
        """Check if function is recursive (directly or indirectly)."""
        # Check direct/indirect recursion via call graph
        reachable = self._get_reachable(func, set())
        if func in reachable:
            return True

        # Check potential recursion via function pointers
        return self._can_recurse_via_pointer(func)

    def _can_recurse_via_pointer(self, func: str) -> bool:
        """Check if function can recurse through indirect calls."""
        if func not in self.address_taken:
            return False

        sig = self.func_signatures.get(func)
        if not sig:
            return True  # Conservative: assume recursive if unknown

        # Get all functions reachable from func
        reachable = self._get_reachable(func, set())

        # Check if any reachable function makes indirect calls
        # that could potentially call back to func
        for callee in reachable:
            if self.indirect_call_sigs.get(callee):
                return True  # Conservative: any indirect call could recurse

        return False

    def find_live_functions(self, entry_points: set[str] | None = None) -> set[str]:
        """Find all functions reachable from entry points.

        Args:
            entry_points: Set of entry point function names. If None, uses 'main'
                         plus any function whose address is taken. When not in
                         whole_program mode, all PUBLIC (non-static) functions
                         are also entry points.

        Returns:
            Set of function names that are reachable (live).
        """
        if entry_points is None:
            entry_points = set()
            # 'main' is always an entry point if it exists
            if "main" in self.call_graph:
                entry_points.add("main")
            # Functions whose addresses are taken are also entry points
            # (they could be called via function pointers)
            entry_points.update(self.address_taken)
            # A naked function is the assembly of the programmer: asm code
            # can enter it, so it stays (and its checks run)
            entry_points.update(n for n in getattr(self, "naked", ())
                                if n in self.call_graph)

            # When not in whole_program mode, all PUBLIC functions are entry points
            # since external code might call them
            if not self.whole_program:
                for func in self.call_graph:
                    if func in self.has_body and not self.is_static.get(func, False):
                        entry_points.add(func)

        live: set[str] = set()
        worklist = list(entry_points)

        while worklist:
            func = worklist.pop()
            if func in live:
                continue
            if func not in self.call_graph:
                continue  # External function or declaration only
            live.add(func)
            # Add all callees to worklist
            for callee in self.call_graph.get(func, set()):
                if callee not in live:
                    worklist.append(callee)

        return live

    def eliminate_dead_functions(self, unit: ast.TranslationUnit) -> ast.TranslationUnit:
        """Remove functions that are never called.

        Keep other declarations and metadata on the translation unit.
        """
        live = self.find_live_functions()

        # Filter top-level items, keeping:
        # - All non-function items (variables, types, etc.)
        # - FunctionDefs that are live
        # - Function prototypes (auto-AST: an ast.Declaration whose
        #   resolved type is a function) — keep for linking
        new_decls = []
        for decl in unit.items:
            if isinstance(decl, ast.FunctionDef):
                nm = function_name(decl)
                if nm in live or decl.body is None:
                    new_decls.append(decl)
            else:
                new_decls.append(decl)

        unit.items = new_decls
        return unit

    def count_calls(self) -> dict[str, int]:
        """Count how many times each function is called."""
        call_counts: dict[str, int] = {}
        for func, callees in self.call_graph.items():
            for callee in callees:
                call_counts[callee] = call_counts.get(callee, 0) + 1
        return call_counts

    def _count_statements(self, stmt) -> int:
        """Count nested statements and declarations for the target cost estimate."""
        if stmt is None:
            return 0
        if isinstance(stmt, ast.CompoundStmt):
            return sum(self._count_statements(item) for item in stmt.items)
        if isinstance(stmt, (ast.IfStmt, ast.IfStmtElse)):
            return (1 + self._count_statements(stmt.then_branch)
                    + self._count_statements(getattr(stmt, "else_branch", None)))
        if isinstance(stmt, (ast.WhileStmt, ast.DoWhileStmt, ast.ForStmt, ast.SwitchStmt)):
            return 1 + self._count_statements(stmt.body)
        if isinstance(stmt, (ast.CaseStmt, ast.DefaultStmt, ast.LabelStmt)):
            return 1 + self._count_statements(stmt.stmt)
        return 1

    def should_inline(self, func_name: str, func_bodies: dict[str, ast.FunctionDef],
                      call_counts: dict[str, int]) -> bool:
        """Check linkage and recursion before applying the target cost estimate."""
        if func_name not in func_bodies:
            return False

        func = func_bodies[func_name]
        if func.body is None:
            return False

        # A naked function is the assembly of the programmer
        if func_name in self.naked:
            return False

        # optnone: the call stays a call
        if func_name in self.optnone:
            return False

        # Don't inline recursive functions
        if self.is_recursive(func_name):
            return False

        # Don't inline variadic functions
        if function_is_variadic(func):
            return False

        # Don't inline if address is taken (could be called via pointer)
        if func_name in self.address_taken:
            return False

        # When not in whole_program mode, don't inline PUBLIC functions
        # (external code might call them)
        if not self.whole_program and not self.is_static.get(func_name, False):
            return False

        return self.inline_cost_allows(func, call_counts.get(func_name, 0))

    def _is_trivial_function(self, func) -> bool:
        """Check if function is trivial (single ``return expr;`` body)."""
        if func.body is None:
            return False
        items = func.body.items or []
        if len(items) != 1:
            return False
        # The auto-AST splits return-with-value into ReturnStmtValue.
        if not isinstance(items[0], ast.ReturnStmtValue):
            return False
        # Don't inline if return type is 64-bit, or any param is 64-bit.
        _, fn_type = resolve_type_from_decl(func.decl_specs, func.declarator)
        if fn_type.kind != "function":
            return False
        if fn_type.return_type and self._is_long_long_type_node(fn_type.return_type):
            return False
        for pt in fn_type.param_types:
            if self._is_long_long_type_node(pt):
                return False
        # An enumeration with a fixed underlying type narrows the value of
        # an argument and of the result (``enum u8 f (int x) { return x; }``
        # gives f (300) == 44): the call keeps its conversions
        if self.enum_fixed_tags:
            for t in [fn_type.return_type, *fn_type.param_types]:
                t = self._inline_strip_typedef(t)
                if (t is not None and t.kind == "enum"
                        and getattr(t, "name", None) in self.enum_fixed_tags):
                    return False
        # Don't inline struct-returning functions. The by-value semantics
        # of ``struct T f()`` requires a temporary buffer; inlining
        # ``*q = f()`` whose body is ``return *p`` would collapse to a
        # single ``*q = *p`` LDIR — wrong when q and p alias (e.g. across
        # the two layouts of a union). Keep the call so __sret_buf gets
        # the temp copy.
        rt = fn_type.return_type
        legacy = getattr(getattr(self, "ast_types", None), "legacy", ast.resolved_to_legacy)
        rt_legacy = legacy(rt) if rt is not None else None
        if isinstance(rt_legacy, lt.StructType):
            return False
        return True

    def _is_long_long_type_node(self, t: lt.TypeNode) -> bool:
        """Check if a type node is a 64-bit integer type (byte-width dispatch)."""
        if isinstance(t, lt.BasicType) or getattr(t, "kind", None) == "basic":
            size = self.type_config.sizeof_basic(t.name)
            return size == 8 and t.name not in ("float", "double", "long double")
        return False

    def _substitute_params(self, expr: ast.Expression,
                          param_map: dict[str, ast.Expression]) -> ast.Expression:
        """Substitute parameter references with argument expressions."""
        if isinstance(expr, ast.Identifier):
            if expr.name.text in param_map:
                return param_map[expr.name.text]
            return expr

        elif isinstance(expr, ast.BinaryOp):
            return ast.BinaryOp(
                op=expr.op,
                left=self._substitute_params(expr.left, param_map),
                right=self._substitute_params(expr.right, param_map),
                pos=expr.pos
            )

        elif isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            cls = type(expr)
            return cls(
                op=expr.op,
                operand=self._substitute_params(expr.operand, param_map),
                pos=expr.pos
            )

        elif isinstance(expr, ast.TernaryOp):
            return ast.TernaryOp(
                condition=self._substitute_params(expr.condition, param_map),
                true_expr=self._substitute_params(expr.true_expr, param_map),
                false_expr=self._substitute_params(expr.false_expr, param_map),
                pos=expr.pos
            )

        elif isinstance(expr, (ast.Call, ast.CallNoArgs)):
            return ast.Call(
                func=self._substitute_params(expr.func, param_map),
                args=[self._substitute_params(a, param_map) for a in expr.args],
                pos=expr.pos
            )

        elif isinstance(expr, ast.Index):
            return ast.Index(
                array=self._substitute_params(expr.array, param_map),
                index=self._substitute_params(expr.index, param_map),
                pos=expr.pos
            )

        elif isinstance(expr, (ast.Member, ast.ArrowMember)):
            # Auto-AST splits dot/arrow into separate node kinds.
            cls = type(expr)
            return cls(
                obj=self._substitute_params(expr.obj, param_map),
                member=expr.member,
                pos=expr.pos
            )

        elif isinstance(expr, ast.Cast):
            return ast.Cast(
                target_type=expr.target_type,
                expr=self._substitute_params(expr.expr, param_map),
                pos=expr.pos
            )

        elif isinstance(expr, ast.SizeofExpr):
            return ast.SizeofExpr(
                operand=self._substitute_params(expr.operand, param_map),
                pos=expr.pos
            )

        # Literals and other expressions don't need substitution
        return expr

    def _args_touch_volatile(self, args, func=None) -> bool:
        """Must a call with these arguments stay a call?  An argument that
        accesses a volatile object is evaluated once, before the body.
        The body may use its parameter twice or not at all, or reach
        another volatile object first, and each changes the accesses (C23
        6.7.3).  Inlining is kept only when the body reads no volatile
        object and uses the parameter exactly once, in a part that always
        runs.  Names are taken from the whole unit, which can only refuse
        more."""
        vol = getattr(self, "_vol_info", None)
        if vol is None or not vol.any:
            return False
        names = vol.all_names()
        risky = [i for i, a in enumerate(args) if vol.touches(a, names)]
        if not risky:
            return False
        if func is None or not self._is_trivial_function(func):
            return True
        body = func.body.items[0].value
        if vol.touches(body, names):
            return True
        params = function_params(func)
        for i in risky:
            if i >= len(params) or not isinstance(params[i], ast.ParamDecl):
                return True
            name = declarator_ident(params[i].declarator)
            if name is None or self._plain_uses(body, name) != 1:
                return True
        return False

    def _plain_uses(self, node, name: str, always: bool = True) -> int:
        """How often ``name`` is used in ``node``; a use in a part that
        may not run (right of && and ||, arms of ?:, sizeof) counts twice."""
        if isinstance(node, (list, tuple)):
            return sum(self._plain_uses(x, name, always) for x in node)
        if not _dcfast.is_dataclass(node) or isinstance(node, type):
            return 0
        if isinstance(node, ast.Identifier):
            if node.name.text != name:
                return 0
            return 1 if always else 2
        if isinstance(node, ast.BinaryOp) and getattr(node.op, "text", node.op) in ("&&", "||"):
            return (self._plain_uses(node.left, name, always)
                    + self._plain_uses(node.right, name, False))
        if isinstance(node, ast.TernaryOp):
            return (self._plain_uses(node.condition, name, always)
                    + self._plain_uses(node.true_expr, name, False)
                    + self._plain_uses(node.false_expr, name, False))
        if isinstance(node, (ast.SizeofExpr, ast.SizeofType)):
            return self._plain_uses(getattr(node, "operand", None), name, False)
        return sum(self._plain_uses(getattr(node, f.name, None), name, always)
                   for f in _dcfast.fields(node) if f.name != "pos")

    def _inline_strip_typedef(self, t, keep16=False):
        """``t`` with file-scope typedef names resolved to their type.
        With ``keep16`` a typedef of a 16-bit int (uint16_t) is returned
        as it was; the caller decides whether the argument needs the
        wrapping Cast (see _inline_arg_is_int16)."""
        reg = getattr(self, "_inline_typedefs", None) or {}
        orig = t
        seen: set[str] = set()
        while (t is not None and t.kind == "typedef" and t.name in reg
               and t.name not in seen):
            seen.add(t.name)
            t = reg[t.name]
        if (keep16 and t is not orig and t is not None and t.kind == "basic"
                and t.name in ("int", "short")
                and getattr(self.type_config, "int_size", 2) == 2):
            return orig
        return t

    def _inline_collect_types(self, node, out: dict) -> None:
        """Declared type of every variable declared under ``node`` (a
        parameter list, a body, or the file scope).  A name declared twice
        with different types is recorded as None (unknown)."""
        from uc_core._dcfast import fields as _dc_fields, is_dataclass
        if isinstance(node, (list, tuple)):
            for x in node:
                self._inline_collect_types(x, out)
            return
        if not is_dataclass(node):
            return
        if isinstance(node, ast.Declaration):
            try:
                if decl_storage_class(node.decl_specs) != "typedef":
                    for nm, full, _i, is_func in iter_var_decls(node):
                        if nm is None or is_func:
                            continue
                        if nm in out and repr(out[nm]) != repr(full):
                            out[nm] = None
                        else:
                            out[nm] = full
            except Exception:
                pass
        if isinstance(node, ast.FunctionDef):
            return          # a nested scope of its own is the caller's job
        for f in _dc_fields(node):
            self._inline_collect_types(getattr(node, f.name, None), out)

    def _inline_local_types(self, func) -> dict:
        """Collect the parameters and local variables in all blocks of the caller."""
        local: dict = {}
        for p in function_params(func):
            if isinstance(p, ast.ParamDecl):
                nm = declarator_ident(p.declarator)
                if nm:
                    try:
                        _, t = resolve_type_from_decl(p.decl_specs, p.declarator)
                    except Exception:
                        t = None
                    local[nm] = t
        self._inline_collect_types(func.body, local)
        return local

    def _inline_arg_is_int16(self, arg, p_type) -> bool:
        """True when ``arg`` is known to be an integer of 16 bits with
        the signedness of the parameter type ``p_type`` (a typedef of a
        16-bit int), so converting it to the parameter type changes
        nothing and the wrapping Cast can be left out."""
        if getattr(self.type_config, "int_size", 2) != 2:
            return False
        want_signed = True
        pt = self._inline_strip_typedef(p_type)
        if pt is None or pt.kind != "basic" or pt.name not in ("int", "short"):
            return False
        want_signed = pt.is_signed is not False

        def is16(t):
            t = self._inline_strip_typedef(t)
            return (t is not None and t.kind == "basic"
                    and t.name in ("int", "short")
                    and (t.is_signed is not False) == want_signed)

        types = getattr(self, "_inline_var_types", {})
        if isinstance(arg, ast.IntLiteral):
            if any(int_flags(arg)[:2]):          # L or LL suffix
                return False
            v = int_value(arg)
            if want_signed:
                return -self.type_config.int_max - 1 <= v <= self.type_config.int_max
            # A decimal 40000 has type long, not unsigned int: left alone
            # it would make ``x + x`` of the unsigned parameter 32 bits.
            # Nor is a plain 300: it is a signed int, so -x, ~x and
            # comparisons would run signed.  Only a U literal is unsigned.
            return int_flags(arg)[2] and 0 <= v <= self.type_config.uint_max
        if isinstance(arg, ast.Identifier):
            t = types.get(arg.name.text)
            return t is not None and is16(t)
        if isinstance(arg, ast.Index) and isinstance(arg.array, ast.Identifier):
            t = types.get(arg.array.name.text)
            if t is not None and t.kind == "array":
                return is16(t.element)
            if t is not None and t.kind == "pointer":
                return is16(t.pointee)
            return False
        if isinstance(arg, ast.Cast):
            tt = arg.target_type
            if not isinstance(tt, lt.BasicType):
                return False
            reg = getattr(self, "_inline_typedefs", None) or {}
            if tt.name in reg:
                return is16(reg[tt.name])
            return (tt.name in ("int", "short")
                    and (tt.is_signed is not False) == want_signed)
        return False

    def _body_writes_params(self, func) -> bool:
        """True if the body of ``func`` modifies one of its parameters."""
        names = set()
        for p in function_params(func):
            if isinstance(p, ast.ParamDecl):
                n = declarator_ident(p.declarator)
                if n:
                    names.add(n)
        return bool(names) and _ast_writes_names(func.body, names)

    def _inline_expr(self, expr: ast.Expression,
                    func_bodies: dict[str, ast.FunctionDef],
                    inlineable: set[str]) -> ast.Expression:
        """Recursively inline function calls in an expression."""
        new = self._inline_expr_raw(expr, func_bodies, inlineable)
        if self.dbg_carry is not None and new is not expr:
            self.dbg_carry(expr, new)      # -g: the copy keeps the mark
        return new

    def _inline_expr_raw(self, expr: ast.Expression,
                         func_bodies: dict[str, ast.FunctionDef],
                         inlineable: set[str]) -> ast.Expression:
        if isinstance(expr, (ast.Call, ast.CallNoArgs)):
            new_args = [self._inline_expr(a, func_bodies, inlineable) for a in expr.args]

            # Direct call to an inlineable function?  Not when an
            # argument has a side effect: the body may use its parameter
            # twice (``x * x`` would run ``k++`` twice) or not at all.
            if (isinstance(expr.func, ast.Identifier)
                    and expr.func.name.text in inlineable
                    and not _ast_has_side_effects(new_args)
                    and not self._args_touch_volatile(
                        new_args, func_bodies[expr.func.name.text])):
                func = func_bodies[expr.func.name.text]
                # Substituting an array for a pointer parameter in sizeof
                # would use the size of the array at the call site. Keep
                # type-sensitive expressions in their original scope.
                from .ast_optimizer import _has_type_use
                if (self._is_trivial_function(func)
                        and not _has_type_use(func.body)
                        and not self._body_writes_params(func)):
                    # Build parameter → argument map via the FnDeclarator.
                    param_map: dict[str, object] = {}
                    params = function_params(func)
                    for i, p in enumerate(params):
                        if not isinstance(p, ast.ParamDecl):
                            continue
                        pname = declarator_ident(p.declarator)
                        if pname is None or i >= len(new_args):
                            continue
                        arg = new_args[i]
                        _, p_type = resolve_type_from_decl(p.decl_specs, p.declarator)
                        p_type = self._inline_strip_typedef(p_type, keep16=True)
                        # When inlining, the implicit "convert arg to
                        # parameter type" that gen_call would do at the
                        # callee's parameter must be explicit.
                        # otherwise narrowing (int→signed char, _Bool
                        # normalize, …) is lost and the body sees the
                        # caller's wider value verbatim. Always wrap a
                        # narrowing param type in an explicit Cast.
                        # Skip the wrap if the arg is already a Cast to
                        # the right narrowing type to avoid double-Cast
                        # bloat (peephole and ast_optimizer don't fold
                        # back-to-back same-target casts).
                        # Wider and same-width types need it too: a
                        # long parameter makes ``x * x`` a 32-bit multiply,
                        # an unsigned one makes ``x > 0`` unsigned.
                        if p_type.kind == "basic" and p_type.name not in (
                                None, "void"):
                            need_cast = True
                            if isinstance(arg, ast.Cast):
                                tt = arg.target_type
                                if (isinstance(tt, lt.BasicType)
                                        and tt.name == p_type.name
                                        and (tt.is_signed is False)
                                        == (p_type.is_signed is False)):
                                    need_cast = False
                            if need_cast:
                                arg = ast.Cast(
                                    target_type=lt.BasicType(
                                        name=p_type.name,
                                        is_signed=(False if p_type.is_signed is False else True)),
                                    expr=arg, pos=ast._Pos(),
                                )
                        elif (p_type.kind == "typedef"
                              and not self._inline_arg_is_int16(arg, p_type)):
                            # A typedef of a 16-bit int (uint16_t): an
                            # argument that is not known to be of that
                            # type is converted to it (a long long or
                            # long is cut, a signed char is re-signed).
                            rt16 = self._inline_strip_typedef(p_type)
                            if (rt16 is not None and rt16.kind == "basic"
                                    and rt16.name in ("int", "short")):
                                arg = ast.Cast(
                                    target_type=lt.BasicType(
                                        name=rt16.name,
                                        is_signed=(False if rt16.is_signed is False else True)),
                                    expr=arg, pos=ast._Pos(),
                                )
                        param_map[pname] = arg
                    # The trivial-function body is a single ReturnStmtValue.
                    ret_stmt = func.body.items[0]
                    body = self._substitute_params(ret_stmt.value, param_map)
                    # Narrow the body's value to the function's return
                    # type. Without this, an inlined ``signed char foo
                    # (...){return a * b;}`` leaks the int-width product
                    # back to the caller, so e.g. ``foo(0xC8, 0xCA) > 0``
                    # sees 3024 > 0 instead of -48 > 0.
                    _, fn_type = resolve_type_from_decl(func.decl_specs, func.declarator)
                    rt = fn_type.return_type if fn_type.kind == "function" else None
                    rt = self._inline_strip_typedef(rt, keep16=True)
                    # Any arithmetic return type: ``long f(int x){return
                    # x;}`` must still yield a long (a variadic argument
                    # pushes 4 bytes), ``unsigned f(...)`` an unsigned.
                    if (rt is not None and rt.kind == "basic"
                            and rt.name not in (None, "void")):
                        body = ast.Cast(
                            target_type=lt.BasicType(
                                name=rt.name,
                                is_signed=(False if rt.is_signed is False else True)),
                            expr=body, pos=ast._Pos(),
                        )
                    elif (rt is not None and rt.kind == "typedef"
                          and not self._inline_arg_is_int16(body, rt)):
                        # A typedef of a 16-bit int (uint16_t) as the
                        # result type: a wider body (``return a;`` with
                        # an unsigned long ``a``) is cut to 16 bits.
                        rt16 = self._inline_strip_typedef(rt)
                        if (rt16 is not None and rt16.kind == "basic"
                                and rt16.name in ("int", "short")):
                            body = ast.Cast(
                                target_type=lt.BasicType(
                                    name=rt16.name,
                                    is_signed=(False if rt16.is_signed is False else True)),
                                expr=body, pos=ast._Pos(),
                            )
                    if self.dbg_note is not None:
                        self.dbg_note(body, expr.func.name.text, expr, func)
                    self._inline_count += 1
                    return body

            # Return call with inlined arguments.
            if isinstance(expr, ast.CallNoArgs) and not new_args:
                return ast.CallNoArgs(
                    func=self._inline_expr(expr.func, func_bodies, inlineable),
                    pos=expr.pos,
                )
            return ast.Call(
                func=self._inline_expr(expr.func, func_bodies, inlineable),
                args=new_args,
                pos=expr.pos,
            )

        elif isinstance(expr, ast.BinaryOp):
            return ast.BinaryOp(
                op=expr.op,
                left=self._inline_expr(expr.left, func_bodies, inlineable),
                right=self._inline_expr(expr.right, func_bodies, inlineable),
                pos=expr.pos
            )

        elif isinstance(expr, ast.UnaryOp):
            return ast.UnaryOp(
                op=expr.op,
                operand=self._inline_expr(expr.operand, func_bodies, inlineable),
                pos=expr.pos,
            )
        elif isinstance(expr, ast.PostfixOp):
            return ast.PostfixOp(
                op=expr.op,
                operand=self._inline_expr(expr.operand, func_bodies, inlineable),
                pos=expr.pos,
            )

        elif isinstance(expr, ast.TernaryOp):
            return ast.TernaryOp(
                condition=self._inline_expr(expr.condition, func_bodies, inlineable),
                true_expr=self._inline_expr(expr.true_expr, func_bodies, inlineable),
                false_expr=self._inline_expr(expr.false_expr, func_bodies, inlineable),
                pos=expr.pos
            )

        elif isinstance(expr, ast.Index):
            return ast.Index(
                array=self._inline_expr(expr.array, func_bodies, inlineable),
                index=self._inline_expr(expr.index, func_bodies, inlineable),
                pos=expr.pos
            )

        elif isinstance(expr, (ast.Member, ast.ArrowMember)):
            cls = type(expr)
            return cls(
                obj=self._inline_expr(expr.obj, func_bodies, inlineable),
                member=expr.member,
                pos=expr.pos
            )

        elif isinstance(expr, ast.Cast):
            return ast.Cast(
                target_type=expr.target_type,
                expr=self._inline_expr(expr.expr, func_bodies, inlineable),
                pos=expr.pos
            )

        return expr

    def _inline_stmt(self, stmt: ast.Statement,
                    func_bodies: dict[str, ast.FunctionDef],
                    inlineable: set[str]) -> ast.Statement:
        """Recursively inline function calls in a statement."""
        if isinstance(stmt, ast.ExpressionStmt):
            if stmt.expr:
                return ast.ExpressionStmt(
                    expr=self._inline_expr(stmt.expr, func_bodies, inlineable),
                    pos=stmt.pos
                )
            return stmt

        elif isinstance(stmt, ast.ReturnStmt):
            return stmt
        elif isinstance(stmt, ast.ReturnStmtValue):
            return ast.ReturnStmtValue(
                value=self._inline_expr(stmt.value, func_bodies, inlineable),
                pos=stmt.pos,
            )

        elif isinstance(stmt, ast.CompoundStmt):
            new_items = []
            for item in stmt.items or []:
                if isinstance(item, ast.Declaration):
                    # Rebuild Declaration with each init_declarator's
                    # initializer recursively inlined.
                    new_inits = []
                    for d in item.declarators or []:
                        if isinstance(d, ast.InitDeclaratorWithInit):
                            new_inits.append(ast.InitDeclaratorWithInit(
                                declarator=d.declarator,
                                init=self._inline_expr(d.init, func_bodies, inlineable),
                                pos=d.pos,
                            ))
                        else:
                            new_inits.append(d)
                    new_items.append(ast.Declaration(
                        decl_specs=item.decl_specs,
                        declarators=new_inits,
                        pos=item.pos,
                    ))
                else:
                    new_items.append(self._inline_stmt(item, func_bodies, inlineable))
            return ast.CompoundStmt(items=new_items, pos=stmt.pos)

        elif isinstance(stmt, ast.IfStmt):
            return ast.IfStmt(
                condition=self._inline_expr(stmt.condition, func_bodies, inlineable),
                then_branch=self._inline_stmt(stmt.then_branch, func_bodies, inlineable),
                pos=stmt.pos,
            )
        elif isinstance(stmt, ast.IfStmtElse):
            return ast.IfStmtElse(
                condition=self._inline_expr(stmt.condition, func_bodies, inlineable),
                then_branch=self._inline_stmt(stmt.then_branch, func_bodies, inlineable),
                else_branch=self._inline_stmt(stmt.else_branch, func_bodies, inlineable),
                pos=stmt.pos,
            )

        elif isinstance(stmt, ast.WhileStmt):
            return ast.WhileStmt(
                condition=self._inline_expr(stmt.condition, func_bodies, inlineable),
                body=self._inline_stmt(stmt.body, func_bodies, inlineable),
                pos=stmt.pos
            )

        elif isinstance(stmt, ast.DoWhileStmt):
            return ast.DoWhileStmt(
                body=self._inline_stmt(stmt.body, func_bodies, inlineable),
                condition=self._inline_expr(stmt.condition, func_bodies, inlineable),
                pos=stmt.pos
            )

        elif isinstance(stmt, ast.ForStmt):
            new_init = stmt.init
            if isinstance(stmt.init, ast.Expression):
                new_init = self._inline_expr(stmt.init, func_bodies, inlineable)
            return ast.ForStmt(
                init=new_init,
                condition=self._inline_expr(stmt.condition, func_bodies, inlineable) if stmt.condition else None,
                update=self._inline_expr(stmt.update, func_bodies, inlineable) if stmt.update else None,
                body=self._inline_stmt(stmt.body, func_bodies, inlineable),
                pos=stmt.pos
            )

        elif isinstance(stmt, ast.SwitchStmt):
            return ast.SwitchStmt(
                expr=self._inline_expr(stmt.expr, func_bodies, inlineable),
                body=self._inline_stmt(stmt.body, func_bodies, inlineable),
                pos=stmt.pos
            )

        elif isinstance(stmt, ast.CaseStmt):
            return ast.CaseStmt(
                value=stmt.value,
                stmt=self._inline_stmt(stmt.stmt, func_bodies, inlineable) if stmt.stmt else None,
                pos=stmt.pos
            )

        elif isinstance(stmt, ast.LabelStmt):
            return ast.LabelStmt(
                label=stmt.label,
                stmt=self._inline_stmt(stmt.stmt, func_bodies, inlineable),
                pos=stmt.pos
            )

        return stmt

    def inline_functions(self, unit: ast.TranslationUnit) -> tuple[ast.TranslationUnit, int]:
        """Inline trivial functions into their call sites.

        Iterates until no more inlining is possible.
        Returns the modified AST and total count of inlined calls.
        """
        from .deadstore import _walk
        self._inline_count = 0
        max_iterations = 10  # Prevent infinite loops
        self._vol_info = VolatileInfo(unit)
        # File-scope typedefs: the parameter and return types of an
        # inlined function (``typedef signed char I8; I8 f(I8 c)``)
        # must be narrowed like the plain type.
        self._inline_typedefs = {}
        for item in unit.items or []:
            if isinstance(item, ast.Declaration):
                try:
                    if decl_storage_class(item.decl_specs) == "typedef":
                        for nm, full, _i, _f in iter_var_decls(item):
                            if nm is not None:
                                self._inline_typedefs[nm] = full
                except Exception:
                    pass

        self._inline_global_types = {}
        for item in unit.items or []:
            if isinstance(item, ast.Declaration):
                self._inline_collect_types(item, self._inline_global_types)
        self._inline_var_types = {}

        for _ in range(max_iterations):
            # Build function body map keyed by IDENT name extracted from
            # each FunctionDef's declarator chain.
            func_bodies: dict[str, object] = {}
            for item in unit.items or []:
                if isinstance(item, ast.FunctionDef) and item.body:
                    nm = declarator_ident(item.declarator)
                    if nm is not None:
                        func_bodies[nm] = item

            # Rebuild call graph for accurate counts
            self.call_graph.clear()
            self.address_taken.clear()
            self.build_call_graph(unit)

            # Count calls
            call_counts = self.count_calls()

            # Find inlineable functions (trivial functions that should be inlined)
            inlineable: set[str] = set()
            for name, func in func_bodies.items():
                if self.should_inline(name, func_bodies, call_counts):
                    if self._is_trivial_function(func):
                        inlineable.add(name)

            if not inlineable:
                break

            # The inliner replaces parameters by name. All other names
            # must still refer to the same declarations in the caller.
            required = {}
            for name in inlineable:
                func = func_bodies[name]
                refs = {n.name.text for n in _walk(func.body) if isinstance(n, ast.Identifier)}
                required[name] = {name} | (refs - set(function_param_names(func)))

            # Transform the AST — copy each FunctionDef, replacing its
            # body with the inlined version.
            before = self._inline_count
            new_items = []
            for item in unit.items or []:
                if (isinstance(item, ast.FunctionDef) and item.body
                        and declarator_ident(item.declarator) not in self.optnone):
                    local = self._inline_local_types(item)
                    self._inline_var_types = self._inline_global_types | local
                    # Check all blocks, even if a local hides a name only
                    # in one block. Keep the call if the names can conflict.
                    safe = {name for name, refs in required.items() if refs.isdisjoint(local)}
                    new_body = self._inline_stmt(item.body, func_bodies, safe)
                    new_items.append(ast.FunctionDef(
                        decl_specs=item.decl_specs,
                        declarator=item.declarator,
                        body=new_body,
                        pos=item.pos,
                    ))
                else:
                    new_items.append(item)

            if self._inline_count == before:
                break
            unit.items = new_items

        return unit, self._inline_count

    def _eval_const_expr(self, expr) -> int | None:
        """Evaluate a constant expression. Returns None if not constant."""
        if isinstance(expr, ast.IntLiteral):
            return int_value(expr)
        elif isinstance(expr, ast.CharLiteral):
            # CharLiteral.value is a Token (text like ``'A'``); decode.
            text = expr.value.text
            i = 0
            while i < len(text) and text[i] != "'":
                i += 1
            inner = text[i + 1:-1]
            if inner.startswith("\\"):
                esc = {"n": 10, "t": 9, "r": 13, "0": 0, "\\": 92,
                       "'": 39, '"': 34, "a": 7, "b": 8, "f": 12, "v": 11}
                val = esc.get(inner[1], ord(inner[1]) if len(inner) > 1 else 0)
            else:
                val = ord(inner) if inner else 0
            if val >= 0x80:
                val = val - 0x100  # Sign extend signed char to int
            return val
        elif isinstance(expr, ast.BoolLiteral):
            return 1 if expr.value else 0
        elif isinstance(expr, ast.UnaryOp):
            operand = self._eval_const_expr(expr.operand)
            if operand is None:
                return None
            if _op(expr) == "-":
                return -operand
            elif _op(expr) == "+":
                return operand
            elif _op(expr) == "~":
                return ~operand
            elif _op(expr) == "!":
                return 0 if operand else 1
        elif isinstance(expr, ast.BinaryOp):
            left = self._eval_const_expr(expr.left)
            right = self._eval_const_expr(expr.right)
            if left is None or right is None:
                return None
            if _op(expr) == "+":
                return left + right
            elif _op(expr) == "-":
                return left - right
            elif _op(expr) == "*":
                return left * right
            elif _op(expr) == "/" and right != 0:
                return left // right
            elif _op(expr) == "%" and right != 0:
                return left % right
            elif _op(expr) == "&":
                return left & right
            elif _op(expr) == "|":
                return left | right
            elif _op(expr) == "^":
                return left ^ right
            elif _op(expr) == "<<":
                return left << right
            elif _op(expr) == ">>":
                return left >> right
            elif _op(expr) == "==":
                return 1 if left == right else 0
            elif _op(expr) == "!=":
                return 1 if left != right else 0
            elif _op(expr) == "<":
                return 1 if left < right else 0
            elif _op(expr) == ">":
                return 1 if left > right else 0
            elif _op(expr) == "<=":
                return 1 if left <= right else 0
            elif _op(expr) == ">=":
                return 1 if left >= right else 0
            elif _op(expr) == "&&":
                return 1 if left and right else 0
            elif _op(expr) == "||":
                return 1 if left or right else 0
        elif isinstance(expr, ast.Cast):
            return self._eval_const_expr(expr.expr)
        elif isinstance(expr, ast.SizeofType):
            # Both CallGraphAnalyzer and CodeGenerator have a ``_var_size_r``
            # method computing the size of a ResolvedType. CodeGenerator
            # also has ``_var_size`` (legacy alias); use the *_r variant
            # which exists on both.
            fn = getattr(self, "_var_size_r", None) or getattr(self, "_var_size", None)
            if fn is None:
                return None
            return fn(expr.target_type)
        elif isinstance(expr, ast.SizeofExpr):
            # For sizeof(expr), we need to infer the expression type
            # This is a simplified version - handles common cases
            return None
        elif isinstance(expr, ast.Identifier):
            # Check if this is an enum constant (only available in CodeGenerator context)
            if hasattr(self, 'ctx') and expr.name.text in self.ctx.enum_constants:
                return self.ctx.enum_constants[expr.name.text]
            # Also check if CallGraphAnalyzer has collected enum values
            if hasattr(self, 'enum_values') and expr.name.text in self.enum_values:
                return self.enum_values[expr.name.text]
        return None

    def _constant_arguments(self, unit):
        """Reuse the argument checks when the backend must keep the signature."""
        from . import known_args
        from .passes import ordinary_unit
        from .program_scan import scan_program

        if not ordinary_unit(unit):
            return
        keep = (self.address_taken | self.naked | self.optnone
                | getattr(self, "extra_roots", set()) | getattr(self, "isr_roots", set()))
        scan = scan_program(unit, function_name)
        analysis = known_args.Analysis(
            unit, scan, keep, self.type_config,
            external=lambda name: not self.whole_program and not self.is_static.get(name))
        for name, body in analysis.bodies.items():
            plan = analysis.candidates(name, body)
            if not plan:
                continue
            uses = {x.name.text for x in known_args.walk(body.fn.body)
                    if isinstance(x, ast.Identifier)}
            values = {i: (key, value) for i, (key, value) in plan[2].items()
                      if key in uses and isinstance(value, ast.IntLiteral)}
            if values:
                yield name, body.fn.body, values

    def _find_constant_params(self, unit: ast.TranslationUnit) -> dict[str, dict[int, int]]:
        return {name: {i: int_value(lit) for i, (_, lit) in values.items()}
                for name, _, values in self._constant_arguments(unit)}

    def propagate_constants(self, unit: ast.TranslationUnit) -> tuple[ast.TranslationUnit, int]:
        """Replace read-only integer parameters. Keep the original call interface."""
        from .known_args import replace

        count = 0
        for _, body, values in list(self._constant_arguments(unit)):
            replace(body, dict(values.values()), {})
            count += len(values)
        return unit, count

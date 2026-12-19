"""Shared, type-aware C expression, statement and loop optimizations."""

from . import integer_types
from .ast_ops import _fields, _is_node
from .volatility import children
from .codegen_helpers import function_name

import copy
from . import ast
from . import _dcfast
from ._const import int_value, int_flags, make_int_lit, char_value
from .c23_parser import Token
from .codegen_helpers import make_identifier
from .type_config import TypeConfig, Z80_CPM
from .floatness import FloatInfo
from .volatility import VolatileInfo


def _iv(lit):
    """Shorthand for int_value when the caller already knows lit is an IntLiteral."""
    return int_value(lit)


# --- auto-AST node helpers -------------------------------------------------
# The Phase-6 auto-AST stores BinaryOp/UnaryOp `.op` as a Token (not a
# str) and carries source position on `.pos` (no `.location`). These
# helpers let the optimizer read operators uniformly and mint
# replacement nodes in the auto-AST shape.

def _op(node) -> str:
    """Operator text of a BinaryOp/UnaryOp. Tolerates a bare str so
    optimizer-minted nodes and any legacy callers both work."""
    o = node.op
    return o.text if hasattr(o, "text") else o


def _idname(ident) -> str:
    """Name text of an Identifier. The auto-AST stores `.name` as a
    Token; the optimizer keys its dataflow tables (copy/CSE/var-type/
    address-taken) by str, so normalize here. Tolerates a bare str."""
    n = ident.name
    return n.text if hasattr(n, "text") else n


# The auto-AST splits function calls into Call (with args) and
# CallNoArgs (no args; no `.args` field) — the same present/absent
# node-split as IfStmt/IfStmtElse. A no-arg call still has side
# effects, so both must be matched everywhere a call is analysed.
_CALL = (ast.Call, ast.CallNoArgs)
_MISSING = object()

# The auto-AST splits member access into Member (`.`) and ArrowMember
# (`->`) — the same present/absent node-split as Call/CallNoArgs.
# They are field-identical (`obj`, `member`, `pos`); only ArrowMember
# implies a pointer dereference. Code that just recurses into the
# object must accept both, or it silently stops at a `->` (which made
# dead-store elimination treat `p = ...; p = &((T*)p)->m[0];` as a
# dead first store — a miscompile).
_MEMBER = (ast.Member, ast.ArrowMember)

# Same present/absent node-split for `case V:` and `default:` — both
# label the next statement, both expose it on `.stmt`. Predicates
# that match only `CaseStmt` silently miss `DefaultStmt`; the most
# damaging case is DCE-after-unconditional-branch removing a
# `default:` block (c-testsuite 00158: a switch with `case 1: …
# break; default: … break;` lost the entire default branch).
_CASE = (ast.CaseStmt, ast.DefaultStmt)


def _call_args(node) -> list:
    """Argument list of a Call/CallNoArgs (CallNoArgs has none)."""
    return getattr(node, "args", None) or []


def _decl_type_key(decl_specs, declarator) -> str | None:
    """A canonical type string for copy-propagation safety, or None to
    refuse (conservative).

    Copy propagation `x -> y` is only sound when `x` and `y` have the
    *identical* type, so the copy performs no implicit conversion
    (float->int truncation, pointer-kind change, ...) and rewriting
    uses of `x` as `y` preserves the type for downstream codegen.

    This deliberately only resolves the unambiguous cases: a bare
    scalar / typedef-name declarator (no pointer / array / function),
    no `volatile`. Anything else returns None (refuse — a missed
    optimization, never a miscompile)."""
    # Pointer/array/function declarators are not a bare ``Declarator``.
    if type(declarator).__name__ != "Declarator":
        return None
    kws: list[str] = []
    for sp in decl_specs or []:
        n = type(sp).__name__
        if n == "BasicTypeSpec":
            kws.append(sp.kw.text)
        elif n == "TypedefNameSpec":
            kws.append("td:" + sp.name.text)
        elif n == "TypeQualifier":
            if getattr(sp.kw, "text", "") == "volatile":
                return None  # a volatile read must not be elided
            # const/restrict don't change the value representation
        elif n == "StorageClass":
            pass  # static/extern/register/... irrelevant to value copy
        else:
            # struct/union/enum/typeof/_BitInt/_Atomic/alignas/...:
            # refuse rather than risk an unsound match.
            return None
    if not kws:
        return None
    # C allows type specifiers in any order; sort so
    # `unsigned long` == `long unsigned`.
    return " ".join(sorted(kws))


def _optok(text: str) -> Token:
    """Synthetic operator/punctuator Token for an optimizer-minted node."""
    return Token(name="OP", text=text, line=0, column=0, offset=0, file_id=0)


def _binop(op: str, left, right) -> "ast.BinaryOp":
    return ast.BinaryOp(left=left, op=_optok(op), right=right)


def _unop(op: str, operand) -> "ast.UnaryOp":
    return ast.UnaryOp(op=_optok(op), operand=operand)


def _is_float_type_node(t) -> bool:
    """A cast target that names float, double or long double.  ast.BasicType
    is a tombstone, so the type node (uc_core.ast_legacy.BasicType) is
    recognised by its class name."""
    return (type(t).__name__ == "BasicType"
            and getattr(t, "name", None) in ("float", "double", "long double"))


def _expr_has_float(node) -> bool:
    """Lexical detection: does `node`'s subtree contain a FloatLiteral
    or a Cast to a floating type? Used by strength-reduction passes
    that mustn't fire on expressions whose runtime value is a float.

    Lexical (no type-resolution) so it's correct for the common period-
    code shapes (`-.5 * (1<<16)`, `1.0 + x`) without needing the full
    type checker. False negatives on opaque calls are fine — we'd just
    miss a strength reduction; we never WRONGLY strength-reduce."""
    if node is None:
        return False
    if isinstance(node, ast.FloatLiteral):
        return True
    if isinstance(node, ast.Cast):
        t = node.target_type
        if _is_float_type_node(t):
            return True
    if isinstance(node, list):
        return any(_expr_has_float(c) for c in node)
    if _dcfast.is_dataclass(node):
        for f in _dcfast.fields(node):
            if _expr_has_float(getattr(node, f.name, None)):
                return True
    return False


# Conversion ranks of the types a literal or a folded result can have.
_INT, _LONG, _LLONG = 1, 2, 3

_FOLD_OPS = frozenset(("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>",
                       "==", "!=", "<", ">", "<=", ">="))


def _has_declaration(node) -> bool:
    """A declaration anywhere in the statement."""
    stack = [node]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack.extend(x)
            continue
        if isinstance(x, ast.Declaration):
            return True
        if not _is_node(x):
            continue
        for f in _fields(x):
            v = getattr(x, f, None)
            if v is not None and not isinstance(v, (str, int)):
                stack.append(v)
    return False


def _has_type_use(node) -> bool:
    """sizeof, typeof, _Generic, alignof or offsetof in the statement."""
    stack = [node]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack.extend(x)
            continue
        if not _is_node(x):
            continue
        if type(x).__name__ in ("SizeofExpr", "SizeofType", "AlignofType",
                                "TypeofExpr", "TypeofType",
                                "TypeofUnqualExpr", "GenericSelection",
                                "_GenericSelection", "OffsetofExpr"):
            return True
        for f in _fields(x):
            v = getattr(x, f, None)
            if v is not None and not isinstance(v, (str, int)):
                stack.append(v)
    return False


def _size_of_tree(node) -> tuple[int, bool]:
    """(the number of nodes, whether a call is in the tree)."""
    count = 0
    calls = False
    stack = [node]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack.extend(x)
            continue
        if not _is_node(x):
            continue
        count += 1
        if type(x).__name__ in ("Call", "CallNoArgs", "AsmStmt",
                                "AsmDeclaration", "StmtExpr"):
            calls = True
        for f in _fields(x):
            v = getattr(x, f, None)
            if v is not None and not isinstance(v, (str, int)):
                stack.append(v)
    return count, calls


def _subst_name(node, name: str, val: int, unsigned: bool):
    """The tree with each use of the variable ``name`` replaced by the
    literal ``val`` (an unsigned literal for an unsigned int)."""
    if isinstance(node, ast.Identifier):
        if _idname(node) == name:
            return make_int_lit(val, unsigned=unsigned)
        return node
    if isinstance(node, list):
        for i, x in enumerate(node):
            node[i] = _subst_name(x, name, val, unsigned)
        return node
    if _is_node(node):
        for f in _fields(node):
            v = getattr(node, f, None)
            if v is None or isinstance(v, (str, int)):
                continue
            new = _subst_name(v, name, val, unsigned)
            if new is not v:
                setattr(node, f, new)
    return node


_FLOW_NODES = (ast.BreakStmt, ast.ContinueStmt, ast.GotoStmt, ast.LabelStmt,
               ast.CaseStmt, ast.DefaultStmt, ast.SwitchStmt)


class ASTOptimizer:
    """Use the target widths for every fold. Drivers can override the costs."""

    unroll_cost = None
    unroll_slack = 0
    speed_unroll_slack = 0
    debug_unroll = False
    unroll_declarations = True
    reduce_multiply = True
    fold_variable_zero = True

    def __init__(self, opt_level: int = 2, type_config: TypeConfig | None = None):
        self.stats: dict[str, int] = {}
        self._changed = False
        self.opt_level = opt_level
        self.type_config = type_config if type_config is not None else Z80_CPM
        # Level 3 state (reset per function):
        self._cse_cache: dict[str, ast.Expression] = {}
        self._cse_deps: dict[str, set[str]] = {}
        self._copies: dict[str, str] = {}
        # name -> conservative type key (str) for copy-prop safety;
        # None means "unknown type, never copy-propagate". See
        # _decl_type_key / _types_compatible_for_copy.
        self._var_types: dict[str, str | None] = {}
        self._address_taken_vars: set[str] = set()
        # True while a function body is walked (level-3 state is valid).
        self._in_function = False
        # Volatile objects (see volatility.py): every pass that drops,
        # merges, duplicates or reorders an access must ask
        # `_touches_volatile` first.  An empty table says "nothing is
        # volatile", the right answer for a pass run without `optimize`.
        self._vol = VolatileInfo()
        self._vol_names = self._vol.file_names
        # Names that may have a floating type (floatness.py): the
        # integer-only rewrites must not fire on such an operand.
        self._float = FloatInfo()

    def _maybe_float(self, expr) -> bool:
        """May `expr` be a float, double or long double?"""
        return self._float.maybe_float(expr)

    def _touches_volatile(self, expr) -> bool:
        """May `expr` access a volatile object (C23 6.7.3)?"""
        return self._vol.touches(expr, self._vol_names)

    def _expr_is_impure(self, expr) -> bool:
        """Side effects, or a volatile access: an expression that may not
        be dropped, duplicated or merged with an equal one."""
        return (self._expr_has_side_effects(expr)
                or self._touches_volatile(expr))

    def optimize(self, tu: ast.TranslationUnit) -> ast.TranslationUnit:
        """Optimize all expressions in the translation unit (multi-pass)."""
        gt = {}
        aliases = {}
        local_typedefs = set()
        for item in tu.items or []:
            if isinstance(item, ast.Declaration):
                typedef = any(isinstance(spec, ast.StorageClass) and spec.kw.text == "typedef"
                              for spec in item.decl_specs)
                for d in item.declarators or []:
                    dd = getattr(d, "declarator", None)
                    nm = getattr(getattr(dd, "name", None), "text", None)
                    key = _decl_type_key(item.decl_specs, dd)
                    if nm is None:
                        continue
                    if typedef:
                        aliases[f"td:{nm}"] = key
                        continue
                    # a name declared twice with different types: unknown
                    if nm in gt and gt[nm] != key:
                        key = None
                    gt[nm] = key
            elif self.speed_unroll and isinstance(item, ast.FunctionDef):
                pending = [item.body]
                while pending:
                    node = pending.pop()
                    if isinstance(node, ast.Declaration) and any(
                            isinstance(spec, ast.StorageClass) and spec.kw.text == "typedef"
                            for spec in node.decl_specs):
                        for d in node.declarators:
                            name = getattr(d.declarator, "name", None)
                            if name is not None:
                                local_typedefs.add(f"td:{name.text}")
                    pending.extend(children(node))
        self._unroll_aliases = {name: key for name, key in aliases.items()
                                if name not in local_typedefs}
        self._global_types = gt
        self._vol = VolatileInfo(tu)
        self._vol_names = self._vol.file_names
        self._float = FloatInfo(tu)
        max_passes = 5
        for _ in range(max_passes):
            self._changed = False
            for item in tu.items or []:
                self._optimize_decl(item)
            if not self._changed:
                break
        return tu

    # === Declaration walkers ===

    def _optimize_decl(self, decl) -> None:
        if isinstance(decl, ast.FunctionDef):
            if function_name(decl) in self.optnone:
                return
            if decl.body is not None:
                self._vol_names = self._vol.names_for(decl)
                self._float.enter(decl)
                if self.opt_level >= 3:
                    self._reset_level3_state()
                    # Track parameter names + a conservative type key
                    # (declarator-shaped; None = unknown -> no copy-prop).
                    for name, tkey in _function_param_typekeys(decl.declarator):
                        self._var_types[name] = tkey
                    self._collect_address_taken(decl.body)
                self._in_function = True
                self._optimize_stmt(decl.body)
                self._in_function = False
                self._float.leave()
                self._vol_names = self._vol.file_names
        elif isinstance(decl, ast.Declaration):
            # A Declaration may carry zero or many init_declarators.
            # Each ``InitDeclaratorWithInit`` has an initializer expression
            # we want to fold; ``InitDeclarator`` has none.
            # The declarators run in order, so at level 3 each one
            # records its effect (see _note_declarator) before the next
            # initialiser is optimised: ``int a = v, b = a++, c = a;``
            # must not read ``a`` as ``v`` in ``c``.
            track = self.opt_level >= 3 and self._in_function
            for init_decl in decl.declarators or []:
                if isinstance(init_decl, ast.InitDeclaratorWithInit):
                    init_decl.init = self._optimize_expr(init_decl.init)
                if track:
                    self._note_declarator(decl, init_decl)

    # === Statement walkers (with dead code elimination) ===

    def _optimize_stmt(self, stmt) -> None:
        self._visit_stmt(stmt)
        if not self.dead_test:
            return
        if isinstance(stmt, ast.CompoundStmt):
            keep = [i for i in stmt.items or []
                    if not self._dead_if(i) and not self._never_entered(i)]
            if len(keep) != len(stmt.items or []):
                stmt.items = keep
                self._stat("dead_test")
                self._changed = True
        elif (isinstance(stmt, (ast.ForStmt, ast.WhileStmt, ast.DoWhileStmt))
              and self._dead_if(stmt.body)):
            stmt.body = ast.EmptyStmt(pos=stmt.pos)
            self._stat("dead_test")
            self._changed = True

    def _visit_stmt(self, stmt: ast.Statement) -> None:
        self._float.clear_memo()
        if (self.opt_level >= 3
                and isinstance(stmt, (ast.LabelStmt,) + _CASE)):
            # A jump can reach a label or a case from anywhere, so no
            # copy or cached expression holds when it is entered.
            self._clear_all_caches()
        if isinstance(stmt, ast.CompoundStmt):
            scope = self._enter_scope(stmt) if self.opt_level >= 3 else None
            new_items: list = []
            replaced = False  # a 1:1 substitution (e.g. loop unroll)
            unreachable = False
            for item in stmt.items:
                if unreachable:
                    # Keep items that contain labels/cases (reachable via goto/switch)
                    if self._contains_label(item):
                        unreachable = False
                        # ast.Statement/ast.Expression are _Removed
                        # tombstones in the auto-AST; dispatch by the
                        # one concrete category instead — a block item
                        # is a declaration or (everything else) a
                        # statement.
                        if isinstance(item, (ast.Declaration, ast.FunctionDef)):
                            self._optimize_decl(item)
                        else:
                            self._optimize_stmt(item)
                        new_items.append(item)
                    else:
                        self._stat("dead_code")
                        self._changed = True
                    continue

                # Level 3: try loop unrolling before normal optimization
                if self.opt_level >= 3 and isinstance(item, ast.ForStmt):
                    unrolled = self._try_loop_unroll(item)
                    if unrolled is not None:
                        # Unrolled into a CompoundStmt; optimize its contents
                        self._optimize_stmt(unrolled)
                        new_items.append(unrolled)
                        replaced = True  # same length, must still write back
                        continue

                if isinstance(item, (ast.Declaration, ast.FunctionDef)):
                    self._optimize_decl(item)
                else:
                    self._optimize_stmt(item)
                new_items.append(item)

                # Level 3: invalidate caches after processing statement
                if self.opt_level >= 3:
                    self._invalidate_caches_for_stmt(item)

                # Check if this statement is a terminator
                if isinstance(item, (ast.ReturnStmt, ast.ReturnStmtValue,
                                     ast.GotoStmt, ast.BreakStmt,
                                     ast.ContinueStmt)):
                    unreachable = True
            if replaced or len(new_items) != len(stmt.items):
                stmt.items = new_items

            # Level 3: dead store elimination on the final list
            if self.opt_level >= 3:
                stmt.items = self._eliminate_dead_stores(stmt.items)
                self._leave_scope(scope)

        elif isinstance(stmt, ast.ExpressionStmt):
            if stmt.expr is not None:
                stmt.expr = self._optimize_expr(stmt.expr)

        elif isinstance(stmt, (ast.IfStmt, ast.IfStmtElse)):
            # The c23 grammar emits two distinct nodes: `IfStmt`
            # (no else, fields condition/then_branch) and
            # `IfStmtElse` (adds else_branch). Read the else via
            # getattr so a plain IfStmt is uniformly "no else", and
            # only write `.else_branch` back when the attribute
            # actually exists (IfStmtElse).
            has_else_attr = hasattr(stmt, "else_branch")
            stmt.condition = self._optimize_expr(stmt.condition)
            else_b = getattr(stmt, "else_branch", None)
            # Constant condition → dead code elimination
            # But only if eliminated branches don't contain labels (goto targets)
            if isinstance(stmt.condition, ast.IntLiteral):
                if _iv(stmt.condition) != 0:
                    # Always true: eliminate else if it has no labels
                    self._optimize_stmt(stmt.then_branch)
                    if else_b is not None:
                        if not self._contains_label(else_b):
                            self._stat("dead_code")
                            self._changed = True
                            if has_else_attr:
                                stmt.else_branch = None
                        else:
                            self._optimize_stmt(else_b)
                else:
                    # Always false
                    then_has_labels = self._contains_label(stmt.then_branch)
                    if not then_has_labels:
                        self._stat("dead_code")
                        self._changed = True
                        if else_b is not None:
                            self._optimize_stmt(else_b)
                            stmt.then_branch = else_b
                            if has_else_attr:
                                stmt.else_branch = None
                            stmt.condition = make_int_lit(1)
                        else:
                            stmt.then_branch = ast.CompoundStmt(items=[])
                    else:
                        # Then-branch has labels, can't eliminate
                        self._optimize_stmt(stmt.then_branch)
                        if else_b is not None:
                            self._optimize_stmt(else_b)
            else:
                if self.opt_level >= 3:
                    # The condition ran before either branch; the else
                    # branch starts from the state before the then branch.
                    self._invalidate_caches_for_expr(stmt.condition)
                    snap = self._snapshot()
                self._optimize_stmt(stmt.then_branch)
                if else_b is not None:
                    if self.opt_level >= 3:
                        self._restore(snap)
                    self._optimize_stmt(else_b)

        elif isinstance(stmt, ast.WhileStmt):
            # The body may run multiple times and re-enter the
            # condition with mutated state. Copy/CSE caches built
            # before the loop don't apply to subsequent iterations,
            # so clear BEFORE optimizing the condition too — otherwise
            # `int *p = head; while (p) { ...; p = next; }` rewrites
            # the loop condition's `p` back to `head` (the pre-loop
            # copy) and the loop runs forever.
            if self.opt_level >= 3:
                self._clear_all_caches()
            stmt.condition = self._optimize_expr(stmt.condition)
            # while(0) → dead loop body (only if no labels inside)
            if (isinstance(stmt.condition, ast.IntLiteral) and _iv(stmt.condition) == 0
                    and not self._contains_label(stmt.body)):
                self._stat("dead_code")
                self._changed = True
                stmt.body = ast.CompoundStmt(items=[])
            else:
                if self.opt_level >= 3:
                    self._clear_all_caches()
                self._optimize_stmt(stmt.body)
                if self.opt_level >= 3:
                    self._clear_all_caches()

        elif isinstance(stmt, ast.DoWhileStmt):
            if self.opt_level >= 3:
                self._clear_all_caches()
            self._optimize_stmt(stmt.body)
            if self.opt_level >= 3:
                self._clear_all_caches()
            stmt.condition = self._optimize_expr(stmt.condition)

        elif isinstance(stmt, ast.ForStmt):
            for_scope = None
            if stmt.init is not None:
                if isinstance(stmt.init, ast.Declaration):
                    if self.opt_level >= 3:
                        for_scope = self._enter_scope(stmt.init)
                    self._optimize_decl(stmt.init)
                else:
                    stmt.init = self._optimize_expr(stmt.init)
            # Clear caches BEFORE condition / update — they re-evaluate
            # on subsequent iterations after the body has potentially
            # mutated state. Same shape as the WhileStmt fix.
            if self.opt_level >= 3:
                self._clear_all_caches()
            if stmt.condition is not None:
                stmt.condition = self._optimize_expr(stmt.condition)
            if stmt.update is not None:
                stmt.update = self._optimize_expr(stmt.update)
            if self.opt_level >= 3:
                self._clear_all_caches()
            self._optimize_stmt(stmt.body)
            if self.opt_level >= 3:
                self._clear_all_caches()
                if for_scope is not None:
                    self._leave_scope(for_scope)

        elif isinstance(stmt, ast.SwitchStmt):
            stmt.expr = self._optimize_expr(stmt.expr)
            self._optimize_stmt(stmt.body)

        elif isinstance(stmt, ast.CaseStmt):
            if stmt.value is not None:
                stmt.value = self._optimize_expr(stmt.value)
            self._optimize_stmt(stmt.stmt)

        elif isinstance(stmt, ast.DefaultStmt):
            self._optimize_stmt(stmt.stmt)

        elif isinstance(stmt, ast.LabelStmt):
            self._optimize_stmt(stmt.stmt)

        elif isinstance(stmt, ast.ReturnStmtValue):
            stmt.value = self._optimize_expr(stmt.value)

    @staticmethod
    def _contains_label(node) -> bool:
        """Check if a statement (or any nested statement) contains a label or case."""
        if isinstance(node, (ast.LabelStmt,) + _CASE):
            return True
        if isinstance(node, ast.CompoundStmt):
            return any(ASTOptimizer._contains_label(item) for item in node.items)
        if isinstance(node, (ast.IfStmt, ast.IfStmtElse)):
            if ASTOptimizer._contains_label(node.then_branch):
                return True
            else_b = getattr(node, "else_branch", None)
            if else_b and ASTOptimizer._contains_label(else_b):
                return True
        if isinstance(node, (ast.WhileStmt, ast.DoWhileStmt, ast.ForStmt)):
            return ASTOptimizer._contains_label(node.body)
        if isinstance(node, ast.SwitchStmt):
            return ASTOptimizer._contains_label(node.body)
        return False

    # === Expression optimizer (bottom-up) ===

    def _optimize_expr(self, expr: ast.Expression) -> ast.Expression:
        """Recursively optimize an expression bottom-up."""
        # Level 3: copy propagation on identifiers
        if self.opt_level >= 3 and isinstance(expr, ast.Identifier):
            nm = _idname(expr)
            if nm in self._copies:
                self._stat("copy_prop")
                self._changed = True
                return make_identifier(self._copies[nm])

        if isinstance(expr, ast.BinaryOp):
            # For assignments, protect LHS from copy propagation
            if _op(expr) in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
                           "^=", "<<=", ">>="):
                # Optimize sub-expressions in LHS (array indices, pointer deref)
                # but NOT a simple Identifier target (no copy prop on lvalues)
                if isinstance(expr.left, ast.Index):
                    expr.left.array = self._optimize_expr(expr.left.array)
                    expr.left.index = self._optimize_expr(expr.left.index)
                elif isinstance(expr.left, _MEMBER):
                    expr.left.obj = self._optimize_expr(expr.left.obj)
                expr.right = self._optimize_expr(expr.right)
                return self._optimize_binary(expr)
            expr.left = self._optimize_expr(expr.left)
            if self.opt_level >= 3 and _op(expr) in ("&&", "||"):
                # Sequence point: the left operand has run.  The right
                # operand may not run, so its effects only kill.
                self._invalidate_caches_for_expr(expr.left)
                snap = self._snapshot()
                expr.right = self._optimize_expr(expr.right)
                self._restore(snap)
                self._invalidate_caches_for_expr(expr.right, True)
            else:
                expr.right = self._optimize_expr(expr.right)
            result = self._optimize_binary(expr)
            # Level 3: CSE after binary optimization
            if self.opt_level >= 3:
                result = self._cse_lookup(result)
            return result
        elif isinstance(expr, ast.UnaryOp):
            # Don't optimize operand of address-of or dereference or ++/--
            if _op(expr) in ("&", "*", "++", "--"):
                return expr
            expr.operand = self._optimize_expr(expr.operand)
            result = self._optimize_unary(expr)
            # Level 3: CSE after unary optimization
            if self.opt_level >= 3:
                result = self._cse_lookup(result)
            return result
        elif isinstance(expr, ast.TernaryOp):
            expr.condition = self._optimize_expr(expr.condition)
            if self.opt_level >= 3:
                # Sequence point after the condition; each branch starts
                # from that state and its effects only kill afterwards.
                self._invalidate_caches_for_expr(expr.condition)
                snap = self._snapshot()
                expr.true_expr = self._optimize_expr(expr.true_expr)
                self._restore(snap)
                expr.false_expr = self._optimize_expr(expr.false_expr)
                self._restore(snap)
                self._invalidate_caches_for_expr(expr.true_expr, True)
                self._invalidate_caches_for_expr(expr.false_expr, True)
            else:
                expr.true_expr = self._optimize_expr(expr.true_expr)
                expr.false_expr = self._optimize_expr(expr.false_expr)
            return self._fold_ternary(expr)
        elif isinstance(expr, _CALL):
            if isinstance(expr, ast.Call):
                expr.args = [self._optimize_expr(a) for a in expr.args]
            return expr
        elif isinstance(expr, ast.Index):
            expr.array = self._optimize_expr(expr.array)
            expr.index = self._optimize_expr(expr.index)
            return expr
        elif isinstance(expr, ast.Cast):
            expr.expr = self._optimize_expr(expr.expr)
            return expr
        elif isinstance(expr, ast.SizeofType):
            # Constant fold sizeof(type) at compile time.
            size = self._sizeof_type(expr.target_type)
            if size is not None:
                self._stat("sizeof_fold")
                self._changed = True
                return make_int_lit(size)
            return expr
        elif isinstance(expr, ast.SizeofExpr):
            # sizeof(string_literal) → array length including null terminator.
            # In the new AST a string literal in expression position is
            # either a single ``StringLiteral`` or a list of them (for
            # adjacent literal concat); compute the total decoded length.
            inner = expr.operand
            strlit_len = _string_literal_byte_length(inner)
            if strlit_len is not None:
                self._stat("sizeof_fold")
                self._changed = True
                return make_int_lit(strlit_len + 1)
            return expr
        elif isinstance(expr, ast.InitializerList):
            # _optimize_expr is total: it returns non-expression nodes
            # (nested InitializerList, designators) unchanged, so it is
            # safe to map over every value here.
            expr.values = [self._optimize_expr(v) for v in expr.values]
            return expr
        return expr

    def _fold_ternary(self, expr):
        """Preserve the common type of both operands of a conditional."""
        t = expr.condition if expr.true_expr is None else expr.true_expr
        f = expr.false_expr
        if (isinstance(expr.condition, ast.IntLiteral)
                and isinstance(t, ast.IntLiteral)
                and isinstance(f, ast.IntLiteral)
                and self._literal_type(t)[:2] == self._literal_type(f)[:2]):
            self._stat("ternary_fold")
            self._changed = True
            return t if int_value(expr.condition) != 0 else f
        return expr

    # ---- typed constant folding

    def _bits(self, rank: int) -> int:
        tc = self.type_config
        return 8 * {_INT: tc.int_size, _LONG: tc.long_size,
                    _LLONG: tc.long_long_size}[rank]

    def _literal_type(self, lit) -> tuple[int, bool, int]:
        """(rank, unsigned, value) of an integer literal (C 6.4.4.1)."""
        value = integer_types.classify(lit, self.type_config)
        if value is None:
            raise ValueError("integer literal is too large for the target")
        number, name, signed = value
        return integer_types.NAMES.index(name) + 1, not signed, number

    def _wrap(self, value: int, rank: int, unsigned: bool) -> int:
        bits = self._bits(rank)
        value &= (1 << bits) - 1
        if not unsigned and value >= (1 << (bits - 1)):
            value -= 1 << bits
        return value

    def _mint(self, value: int, rank: int, unsigned: bool):
        lit = make_int_lit(value, unsigned=unsigned)
        suffix = {_INT: "", _LONG: "L", _LLONG: "LL"}[rank]
        if suffix:
            tok = lit.value
            lit = ast.IntLiteral(value=type(tok)(
                name=tok.name, text=tok.text + suffix, line=0, column=0,
                offset=0, file_id=0), pos=lit.pos)
        return lit

    def _common(self, a, b) -> tuple[int, bool]:
        """Usual arithmetic conversions (C 6.3.1.8) of two literal types."""
        names = integer_types.NAMES
        name, unsigned = integer_types.common_type(
            self.type_config, (names[a[0] - 1], a[1]), (names[b[0] - 1], b[1]))
        return names.index(name) + 1, unsigned

    def _fold_typed(self, op: str, left, right):
        """Fold ``left op right``; None when C leaves it undefined."""
        lt_, rt_ = self._literal_type(left), self._literal_type(right)
        if op in ("<<", ">>"):
            rank, unsigned, a = lt_
            n = rt_[2]
            if not 0 <= n < self._bits(rank):
                return None
            a = self._wrap(a, rank, unsigned)
            result = a << n if op == "<<" else a >> n
            return self._mint(self._wrap(result, rank, unsigned),
                              rank, unsigned)
        rank, unsigned = self._common(lt_, rt_)
        a = self._wrap(lt_[2], rank, unsigned)
        b = self._wrap(rt_[2], rank, unsigned)
        if op in ("==", "!=", "<", ">", "<=", ">="):
            result = {"==": a == b, "!=": a != b, "<": a < b, ">": a > b,
                      "<=": a <= b, ">=": a >= b}[op]
            return make_int_lit(int(result))
        if op in ("/", "%"):
            if b == 0:
                return None
            q = abs(a) // abs(b)
            if (a < 0) != (b < 0):
                q = -q
            result = q if op == "/" else a - q * b
        else:
            result = {"+": a + b, "-": a - b, "*": a * b, "&": a & b,
                      "|": a | b, "^": a ^ b}[op]
        return self._mint(self._wrap(result, rank, unsigned), rank, unsigned)

    def _optimize_binary(self, expr: ast.BinaryOp) -> ast.Expression:
        op = _op(expr)
        left = expr.left
        right = expr.right

        # Skip assignment operators
        if op in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
            return expr

        # Skip logical short-circuit and comma (side effects)
        if op in ("&&", "||", ","):
            return expr

        if (op in ("^", "-") and self._is_same_identifier(left, right)
                and not (self.fold_variable_zero and self._plain_int(left))):
            # Replacing ``x ^ x`` or ``x - x`` with int zero can change the
            # type of the result. ``(-31932 + (ul ^ ul)) >> 31`` is an
            # unsigned long shift, and with an int it shifted a negative.
            return expr
        if (op in _FOLD_OPS and isinstance(expr.left, ast.IntLiteral)
                and isinstance(expr.right, ast.IntLiteral)):
            folded = self._fold_typed(op, expr.left, expr.right)
            if folded is None:
                return expr
            self._stat("const_fold")
            self._changed = True
            return folded

        # === Strength reduction: multiply by power-of-2 ===
        if op == "*":
            result = self._strength_reduce_mul(expr)
            if result is not None:
                return result

        # Division needs the converted type of the left operand. A suffix
        # on the divisor alone cannot justify an unsigned shift.

        if (self.reduce_multiply and op in ("/", "%")
                and isinstance(left, ast.Identifier)
                and self._object_key(left) in ("unsigned", "int unsigned")
                and isinstance(right, ast.IntLiteral)
                and self._literal_type(right)[0] == _INT):
            shift = self._log2_if_power_of_2(_iv(right))
            if shift is not None and shift > 0:
                self._stat("div_to_shift" if op == "/" else "mod_to_and")
                self._changed = True
                if op == "/":
                    return _binop(">>", left, make_int_lit(shift))
                return _binop("&", left, make_int_lit(_iv(right) - 1, unsigned=True))

        # === Algebraic identity elements ===
        r = self._simplify_identity(expr)
        if r is not None:
            return r

        # === Algebraic zero elements ===
        r = self._simplify_zero(expr)
        if r is not None:
            return r

        # === Self-referential identities (only for side-effect-free operands) ===
        # A volatile object is read twice, not once.
        # x - x and x == x are not 0 and 1 for a float (NaN, infinity),
        # and the integer 0 has the wrong type for it.
        if (self._is_same_identifier(left, right)
                and not self._touches_volatile(left)
                and not self._maybe_float(left)):
            if op == "&" or op == "|":
                self._stat("self_identity")
                self._changed = True
                return left
            if op == "^" or op == "-":
                self._stat("self_zero")
                self._changed = True
                return make_int_lit(0)
            # Comparison simplifications
            if op == "==":
                self._stat("self_cmp")
                self._changed = True
                return make_int_lit(1)
            if op == "!=":
                self._stat("self_cmp")
                self._changed = True
                return make_int_lit(0)
            if op == "<" or op == ">":
                self._stat("self_cmp")
                self._changed = True
                return make_int_lit(0)
            if op == "<=" or op == ">=":
                self._stat("self_cmp")
                self._changed = True
                return make_int_lit(1)

        # === Idempotent boolean simplifications ===
        r = self._simplify_idempotent(expr)
        if r is not None:
            return r

        # === Nested constant folding ===
        r = self._nested_const_fold(expr)
        if r is not None:
            return r

        # === Level 3: Commutative normalization ===
        if self.opt_level >= 3:
            r = self._normalize_commutative(expr)
            if r is not None:
                return r

        return expr

    # === Unary operation optimizer ===

    def _optimize_unary(self, expr: ast.UnaryOp) -> ast.Expression:
        op = _op(expr)
        operand = expr.operand

        if op in ("-", "~", "+") and isinstance(expr.operand, ast.IntLiteral):
            rank, unsigned, v = self._literal_type(expr.operand)
            v = self._wrap(v, rank, unsigned)
            result = {"-": -v, "~": ~v, "+": v}[op]
            self._stat("const_fold_unary")
            self._changed = True
            return self._mint(self._wrap(result, rank, unsigned),
                              rank, unsigned)
        if op == "!" and isinstance(operand, ast.IntLiteral):
            self._stat("const_fold_unary")
            self._changed = True
            return make_int_lit(int(_iv(operand) == 0))

        # Double negation: -(-x) → x, ~(~x) → x
        if isinstance(operand, ast.UnaryOp) and _op(operand) == op and op in ("-", "~"):
            self._stat("double_neg")
            self._changed = True
            return operand.operand

        # NOTE: !!x is NOT the same as x (!!5 == 1, not 5)
        # Only -(-x) and ~(~x) are safe identity eliminations

        return expr

    # === Strength reduction helpers ===

    def _object_key(self, expr):
        name = _idname(expr)
        return self._var_types.get(name, self._global_types.get(name))

    def _plain_int(self, expr):
        return (isinstance(expr, ast.Identifier)
                and self._object_key(expr) in ("int", "int signed", "signed", "char", "char signed", "char unsigned")
                and not self._touches_volatile(expr))

    def _strength_reduce_mul(self, expr: ast.BinaryOp) -> ast.Expression | None:
        """Reduce multiply by power-of-2 to shift or addition."""
        left = expr.left
        right = expr.right

        # x * 2^n → x << n  (also handles 2^n * x)
        const, other = None, None
        if isinstance(right, ast.IntLiteral):
            const, other = right, left
        elif isinstance(left, ast.IntLiteral):
            const, other = left, right

        if not self.reduce_multiply or const is None:
            return None
        if self._literal_type(const)[:2] != (_INT, False):
            return None
        if not self._plain_int(other) and not (
                isinstance(other, _MEMBER) and not self._maybe_float(other)
                and not self._touches_volatile(other)):
            return None

        val = _iv(const)

        # x * 0 → 0 (handled by zero elements)
        # x * 1 → x (handled by identity elements)
        if val <= 1:
            return None

        shift = self._log2_if_power_of_2(val)
        if shift == 1 and self._touches_volatile(other):
            # x + x would read the object twice and x << 1 is wrong for a
            # float: leave the multiply to the code generator.
            return None
        if shift is not None:
            self._stat("mul_to_shift")
            self._changed = True
            if shift == 1 and not self._expr_is_impure(other):
                # Double a value with one addition.
                # Skip when `other` has side effects — duplicating a
                # `(n += 5)` or function-call operand would fire the
                # effect twice and produce the wrong value.
                return _binop("+", other, other)
            return _binop("<<", other, make_int_lit(shift))

        return None

    # === Algebraic simplification helpers ===

    def _simplify_identity(self, expr):
        """Keep suffixes that can change the result type, even at equal widths."""
        for e in (expr.left, expr.right):
            if isinstance(e, ast.IntLiteral) and any(int_flags(e)[:3]):
                return None
        op = expr.op.text if hasattr(expr.op, "text") else expr.op
        if op == "%" and not (self.fold_variable_zero and self._plain_int(expr.left)):
            # ``x % 1`` is a 0 of the type of x promoted, not an int 0:
            # ``1 ? s : (l % 1)`` is a long and ``u /= (...)`` divides
            # by a long.  Left to the code generator.
            return None
        left, right = expr.left, expr.right
        l_zero = isinstance(left, ast.IntLiteral) and _iv(left) == 0
        r_zero = isinstance(right, ast.IntLiteral) and _iv(right) == 0
        l_one = isinstance(left, ast.IntLiteral) and _iv(left) == 1
        r_one = isinstance(right, ast.IntLiteral) and _iv(right) == 1

        # x + 0 is not x for a float x of -0.0.
        if op == "+" and (self._maybe_float(left) or self._maybe_float(right)):
            return None

        result = None
        if op == "+":
            if r_zero:
                result = left
            elif l_zero:
                result = right
        elif op == "-":
            if r_zero:
                result = left
        elif op == "*":
            if r_one:
                result = left
            elif l_one:
                result = right
        elif op == "/":
            if r_one:
                result = left
        elif op == "%":
            # x % 1 → 0  (only when x is side-effect-free)
            if r_one and not self._expr_is_impure(left):
                self._stat("identity")
                self._changed = True
                return make_int_lit(0)
        elif op in ("<<", ">>"):
            if r_zero:
                result = left
        elif op == "|":
            if r_zero:
                result = left
            elif l_zero:
                result = right
        elif op == "^":
            if r_zero:
                result = left
            elif l_zero:
                result = right
        elif op == "&":
            # x & 0 handled in _simplify_zero
            pass

        if result is not None:
            self._stat("identity")
            self._changed = True
        return result

    def _simplify_zero(self, expr):
        if not self.fold_variable_zero or _op(expr) not in ("*", "&"):
            return None
        for x, k in ((expr.left, expr.right), (expr.right, expr.left)):
            if (self._plain_int(x) and isinstance(k, ast.IntLiteral)
                    and self._literal_type(k) == (_INT, False, 0)):
                self._stat("zero_element")
                self._changed = True
                return make_int_lit(0)
        return None

    def _simplify_idempotent(self, expr: ast.BinaryOp) -> ast.Expression | None:
        """Simplify idempotent boolean patterns: (a & b) & b → a & b, etc."""
        op = _op(expr)
        left = expr.left
        right = expr.right

        # (a OP b) OP b → a OP b   (for & and |)
        if op in ("&", "|") and isinstance(left, ast.BinaryOp) and _op(left) == op:
            if self._touches_volatile(right):
                return None          # (a | v) | v reads v twice
            if self._is_same_identifier(right, left.right):
                self._stat("idempotent")
                self._changed = True
                return left
            if self._is_same_identifier(right, left.left):
                self._stat("idempotent")
                self._changed = True
                return left

        return None

    # === Nested constant folding ===

    # (outer op, inner op) -> (new op, how c3 is made from c1 and c2)
    _NESTED = {
        ("+", "+"): ("+", lambda c1, c2: c1 + c2),
        ("+", "-"): ("+", lambda c1, c2: c2 - c1),
        ("-", "+"): ("+", lambda c1, c2: c1 - c2),
        ("-", "-"): ("-", lambda c1, c2: c1 + c2),
        ("*", "*"): ("*", lambda c1, c2: c1 * c2),
    }

    def _fits(self, value: int, rank: int, unsigned: bool) -> bool:
        bits = self._bits(rank)
        if unsigned:
            return 0 <= value < (1 << bits)
        return -(1 << (bits - 1)) <= value < (1 << (bits - 1))

    def _nested_const_fold(self, expr):
        """(x op c1) op c2 -> x op c3, with c3 of the common type of c1, c2.

        uc_core wraps c3 to the width of the literals, without a sign:
        ``(x - 31) - (-127)`` became ``x - 65440``, a long constant, and
        a long x then lost 65536 on the way.  c3 is made here from the
        exact values, and the fold is not made when c3 does not fit the
        common type of c1 and c2 (x may be wider than either).
        """
        inner = expr.left
        outer = expr.op.text if hasattr(expr.op, "text") else expr.op
        if self._maybe_float(inner):
            return None          # (f + 1) + 2 is not f + 3 in a float
        if (isinstance(expr.right, ast.IntLiteral)
                and isinstance(inner, ast.BinaryOp)
                and isinstance(inner.right, ast.IntLiteral)):
            iop = inner.op.text if hasattr(inner.op, "text") else inner.op
            rule = self._NESTED.get((outer, iop))
            if rule is not None:
                t1 = self._literal_type(inner.right)
                t2 = self._literal_type(expr.right)
                if t1[0] != t2[0]:
                    # The inner operation wraps at the width of its own
                    # type: `(u + 65535u) - 256ULL` is `3 - 256` in 64
                    # bits, not `u + 65279`.
                    return None
                rank, unsigned = self._common(t1, t2)
                c3 = rule[1](self._wrap(t1[2], t1[0], t1[1]),
                             self._wrap(t2[2], t2[0], t2[1]))
                if not self._fits(c3, rank, unsigned):
                    return None
                new_op = rule[0]
                if new_op == "-" and c3 < 0 and self._fits(-c3, rank, unsigned):
                    new_op, c3 = "+", -c3
                elif new_op == "-" and c3 < 0:
                    return None
                self._stat("nested_fold")
                self._changed = True
                if c3 == 0 and new_op in ("+", "-"):
                    return inner.left
                return _binop(new_op, inner.left,
                              self._mint(c3, rank, unsigned))
        if (isinstance(expr.right, ast.IntLiteral)
                and isinstance(inner, ast.BinaryOp)
                and isinstance(inner.right, ast.IntLiteral)
                and self._literal_type(inner.right)[0]
                != self._literal_type(expr.right)[0]
                and (expr.op.text if hasattr(expr.op, "text") else expr.op)
                in ("+", "-", "*")):
            return None
        result = self._fold_nested_bits(expr)
        if (isinstance(result, ast.BinaryOp)
                and isinstance(result.right, ast.IntLiteral)
                and isinstance(expr.right, ast.IntLiteral)
                and isinstance(inner, ast.BinaryOp)
                and isinstance(inner.right, ast.IntLiteral)):
            rank, unsigned = self._common(self._literal_type(inner.right),
                                          self._literal_type(expr.right))
            if rank != _INT or unsigned:
                c3 = self._wrap(int_value(result.right), rank, unsigned)
                result.right = self._mint(c3, rank, unsigned)
        return result

    def _fold_nested_bits(self, expr):
        """Fold nested constants: (x + c1) + c2 → x + (c1+c2), etc."""
        op = _op(expr)
        right = expr.right
        left = expr.left

        if not isinstance(right, ast.IntLiteral):
            return None

        # Reassociating (f + 1) + 2 or (f * 3) * 5 changes the rounding
        # of a float, and the wrapped constant is an integer's.
        if self._maybe_float(left):
            return None

        c2 = _iv(right)

        if isinstance(left, ast.BinaryOp) and isinstance(left.right, ast.IntLiteral):
            inner_op = _op(left)
            c1 = _iv(left.right)
            x = left.left
            # Use wider mask of the two constants
            is_unsigned = int_flags(right)[2] or int_flags(left.right)[2]
            mask = max(self._literal_mask(right), self._literal_mask(left.right))
            if (op in ("+", "-", "*") and inner_op in ("+", "-", "*")
                    and self._literal_mask(right)
                    != self._literal_mask(left.right)):
                # The inner operation wraps at the width of its own type;
                # `(u + 65535u) - 256ULL` is `3 - 256` in 64 bits, not
                # `u + 65279` (the constants have different widths, so the
                # outer type is wider than the inner one).
                return None

            def _new(val: int) -> ast.IntLiteral:
                # Preserve unsignedness: a fold of `4 - 8U` is 4294967292
                # which, minted as a bare decimal, doesn't fit int/32-bit
                # long and wrongly promotes to long long. Tagging it
                # unsigned keeps it `unsigned int` (32-bit). Mirrors the
                # main const-fold path (see make_int_lit call below).
                return make_int_lit(val, unsigned=is_unsigned)

            # (x + c1) + c2 → x + (c1 + c2)
            if op == "+" and inner_op == "+":
                combined = (c1 + c2) & mask
                # Sign-extend: if high bit set, convert to negative
                sign_bit = (mask + 1) >> 1
                if combined >= sign_bit and not (int_flags(right)[2] or int_flags(left.right)[2]):
                    combined -= (mask + 1)
                self._stat("nested_fold")
                self._changed = True
                return _binop("+", x, _new(combined))

            # (x - c1) + c2 → x + (c2 - c1)
            if op == "+" and inner_op == "-":
                combined = (c2 - c1) & mask
                sign_bit = (mask + 1) >> 1
                if combined >= sign_bit and not (int_flags(right)[2] or int_flags(left.right)[2]):
                    combined -= (mask + 1)
                self._stat("nested_fold")
                self._changed = True
                if combined == 0:
                    return x
                return _binop("+", x, _new(combined))

            # (x + c1) - c2 → x + (c1 - c2)
            if op == "-" and inner_op == "+":
                combined = (c1 - c2) & mask
                sign_bit = (mask + 1) >> 1
                if combined >= sign_bit and not (int_flags(right)[2] or int_flags(left.right)[2]):
                    combined -= (mask + 1)
                self._stat("nested_fold")
                self._changed = True
                if combined == 0:
                    return x
                return _binop("+", x, _new(combined))

            # (x - c1) - c2 → x - (c1 + c2)
            if op == "-" and inner_op == "-":
                combined = (c1 + c2) & mask
                self._stat("nested_fold")
                self._changed = True
                return _binop("-", x, _new(combined))

            # (x * c1) * c2 → x * (c1 * c2)
            if op == "*" and inner_op == "*":
                combined = (c1 * c2) & mask
                self._stat("nested_fold")
                self._changed = True
                return _binop("*", x, _new(combined))

            # (x << c1) << c2 → x << (c1 + c2)
            if op == "<<" and inner_op == "<<":
                combined = c1 + c2
                if combined >= 16:     # operand width unknown: may be 0/fill
                    return None
                self._stat("nested_fold")
                self._changed = True
                return _binop("<<", x, make_int_lit(combined))

            # (x >> c1) >> c2 → x >> (c1 + c2)
            if op == ">>" and inner_op == ">>":
                combined = c1 + c2
                if combined >= 16:
                    return None
                self._stat("nested_fold")
                self._changed = True
                return _binop(">>", x, make_int_lit(combined))

        return None

    # === Level 3: Helper infrastructure ===

    def _reset_level3_state(self) -> None:
        """Reset all level-3 optimization state (called at function entry)."""
        self._cse_cache.clear()
        self._cse_deps.clear()
        self._copies.clear()
        self._var_types.clear()
        self._address_taken_vars.clear()

    def _collect_address_taken(self, node) -> None:
        """Pre-pass: find all variables whose address is taken (&var)."""
        if isinstance(node, ast.UnaryOp) and _op(node) == "&":
            if isinstance(node.operand, ast.Identifier):
                self._address_taken_vars.add(_idname(node.operand))
        # Recurse into children
        if isinstance(node, ast.CompoundStmt):
            for item in node.items:
                self._collect_address_taken(item)
        elif isinstance(node, ast.ExpressionStmt):
            if node.expr is not None:
                self._collect_address_taken(node.expr)
        elif isinstance(node, (ast.IfStmt, ast.IfStmtElse)):
            self._collect_address_taken(node.condition)
            self._collect_address_taken(node.then_branch)
            else_b = getattr(node, "else_branch", None)
            if else_b is not None:
                self._collect_address_taken(else_b)
        elif isinstance(node, ast.WhileStmt):
            self._collect_address_taken(node.condition)
            self._collect_address_taken(node.body)
        elif isinstance(node, ast.DoWhileStmt):
            self._collect_address_taken(node.body)
            self._collect_address_taken(node.condition)
        elif isinstance(node, ast.ForStmt):
            if node.init is not None:
                self._collect_address_taken(node.init)
            if node.condition is not None:
                self._collect_address_taken(node.condition)
            if node.update is not None:
                self._collect_address_taken(node.update)
            self._collect_address_taken(node.body)
        elif isinstance(node, ast.SwitchStmt):
            self._collect_address_taken(node.expr)
            self._collect_address_taken(node.body)
        elif isinstance(node, _CASE):
            self._collect_address_taken(node.stmt)
        elif isinstance(node, ast.LabelStmt):
            self._collect_address_taken(node.stmt)
        elif isinstance(node, ast.ReturnStmtValue):
            self._collect_address_taken(node.value)
        elif isinstance(node, ast.ReturnStmt):
            pass  # bare `return;` — nothing to walk
        elif isinstance(node, ast.BinaryOp):
            self._collect_address_taken(node.left)
            self._collect_address_taken(node.right)
        elif isinstance(node, (ast.UnaryOp, ast.PostfixOp)):
            self._collect_address_taken(node.operand)
        elif isinstance(node, ast.TernaryOp):
            self._collect_address_taken(node.condition)
            self._collect_address_taken(node.true_expr)
            self._collect_address_taken(node.false_expr)
        elif isinstance(node, _CALL):
            self._collect_address_taken(node.func)
            for arg in _call_args(node):
                self._collect_address_taken(arg)
        elif isinstance(node, ast.Index):
            self._collect_address_taken(node.array)
            self._collect_address_taken(node.index)
        elif isinstance(node, ast.Cast):
            self._collect_address_taken(node.expr)
        elif isinstance(node, ast.Declaration):
            for d in node.declarators or []:
                if isinstance(d, ast.InitDeclaratorWithInit):
                    self._collect_address_taken(d.init)

    @staticmethod
    def _expr_key(expr: ast.Expression) -> str | None:
        """Return a hashable key for a pure expression, or None if it has side effects."""
        if isinstance(expr, ast.IntLiteral):
            return f"INT:{_iv(expr)}:" + str(int_flags(expr))
        if isinstance(expr, ast.CharLiteral):
            from ._const import char_value
            return f"CHR:{char_value(expr)}"
        if isinstance(expr, ast.Identifier):
            return f"ID:{expr.name.text}"
        if isinstance(expr, ast.BinaryOp):
            # Skip assignment and short-circuit ops
            if _op(expr) in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
                           "^=", "<<=", ">>=", "&&", "||", ","):
                return None
            lk = ASTOptimizer._expr_key(expr.left)
            rk = ASTOptimizer._expr_key(expr.right)
            if lk is None or rk is None:
                return None
            return f"BIN:{_op(expr)}:{lk}:{rk}"
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            if _op(expr) in ("++", "--", "*", "&"):
                return None  # side effects or pointer deref
            ok = ASTOptimizer._expr_key(expr.operand)
            if ok is None:
                return None
            return f"UNA:{_op(expr)}:{ok}"
        if isinstance(expr, ast.Cast):
            ek = ASTOptimizer._expr_key(expr.expr)
            if ek is None:
                return None
            # The whole target type is part of the key: (signed char)x,
            # (unsigned char)x, (short)x and (U16)x are different values.
            # The type nodes are dataclasses whose repr names every
            # field; a node without such a repr (an object address in
            # the text) never matches another and so is never merged.
            tk = repr(expr.target_type)
            return f"CAST:{tk}:{ek}"
        # Calls, Index, Member, etc. are not pure for CSE purposes
        return None

    @staticmethod
    def _get_expr_vars(expr: ast.Expression) -> set[str]:
        """Get all variable names referenced in an expression tree."""
        result: set[str] = set()
        if isinstance(expr, ast.Identifier):
            result.add(_idname(expr))
        elif isinstance(expr, ast.BinaryOp):
            result.update(ASTOptimizer._get_expr_vars(expr.left))
            result.update(ASTOptimizer._get_expr_vars(expr.right))
        elif isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            result.update(ASTOptimizer._get_expr_vars(expr.operand))
        elif isinstance(expr, ast.TernaryOp):
            result.update(ASTOptimizer._get_expr_vars(expr.condition))
            result.update(ASTOptimizer._get_expr_vars(expr.true_expr))
            result.update(ASTOptimizer._get_expr_vars(expr.false_expr))
        elif isinstance(expr, _CALL):
            result.update(ASTOptimizer._get_expr_vars(expr.func))
            for arg in _call_args(expr):
                result.update(ASTOptimizer._get_expr_vars(arg))
        elif isinstance(expr, ast.Index):
            result.update(ASTOptimizer._get_expr_vars(expr.array))
            result.update(ASTOptimizer._get_expr_vars(expr.index))
        elif isinstance(expr, ast.Cast):
            result.update(ASTOptimizer._get_expr_vars(expr.expr))
        elif isinstance(expr, _MEMBER):
            result.update(ASTOptimizer._get_expr_vars(expr.obj))
        return result

    @staticmethod
    def _expr_has_side_effects(expr: ast.Expression) -> bool:
        """Check if an expression has side effects."""
        if isinstance(expr, (ast.Call, ast.CallNoArgs, ast.StmtExpr)):
            return True
        # `va_arg(ap, T)` advances the va_list pointer — that's a
        # side effect. Without this, `va_arg(ap, int) * 2` got
        # strength-reduced to `va_arg + va_arg`, evaluating va_arg
        # twice and skipping a value.
        if isinstance(expr, ast.VaArgExpr):
            return True
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            if _op(expr) in ("++", "--"):
                return True
            return ASTOptimizer._expr_has_side_effects(expr.operand)
        if isinstance(expr, ast.BinaryOp):
            if _op(expr) in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
                           "^=", "<<=", ">>="):
                return True
            return (ASTOptimizer._expr_has_side_effects(expr.left) or
                    ASTOptimizer._expr_has_side_effects(expr.right))
        if isinstance(expr, ast.TernaryOp):
            return (ASTOptimizer._expr_has_side_effects(expr.condition) or
                    ASTOptimizer._expr_has_side_effects(expr.true_expr) or
                    ASTOptimizer._expr_has_side_effects(expr.false_expr))
        if isinstance(expr, ast.Index):
            return (ASTOptimizer._expr_has_side_effects(expr.array) or
                    ASTOptimizer._expr_has_side_effects(expr.index))
        if isinstance(expr, ast.Cast):
            return ASTOptimizer._expr_has_side_effects(expr.expr)
        # `s.m` and `p->m`: the access itself doesn't have a side
        # effect, but the object expression may. Without this,
        # `make().x * 2` got strength-reduced to
        # `make().x + make().x`, calling `make()` twice.
        if isinstance(expr, _MEMBER):
            return ASTOptimizer._expr_has_side_effects(expr.obj)
        # Compound literals: `(T){init}` evaluates each initializer
        # when the literal is materialized. Without this,
        # `(struct S){f()}.x * 2` calls f() twice.
        if isinstance(expr, ast.Compound):
            return ASTOptimizer._expr_has_side_effects(expr.init)
        if isinstance(expr, ast.InitializerList):
            for v in expr.values:
                if isinstance(v, ast.DesignatedInit):
                    if ASTOptimizer._expr_has_side_effects(v.value):
                        return True
                elif ASTOptimizer._expr_has_side_effects(v):
                    return True
            return False
        return False

    @staticmethod
    def _expr_has_pointer_or_call(expr: ast.Expression) -> bool:
        """Does `expr` contain a pointer dereference or a function
        call? Used by the dead-store eliminator to bail when the
        second store's RHS could observe the first via aliasing.
        """
        if isinstance(expr, ast.UnaryOp) and _op(expr) == "*":
            return True
        if isinstance(expr, ast.ArrowMember):
            return True
        if isinstance(expr, _CALL):
            return True
        if isinstance(expr, ast.BinaryOp):
            return (
                ASTOptimizer._expr_has_pointer_or_call(expr.left)
                or ASTOptimizer._expr_has_pointer_or_call(expr.right)
            )
        if isinstance(expr, ast.UnaryOp):
            return ASTOptimizer._expr_has_pointer_or_call(expr.operand)
        if isinstance(expr, ast.TernaryOp):
            return (
                ASTOptimizer._expr_has_pointer_or_call(expr.condition)
                or ASTOptimizer._expr_has_pointer_or_call(expr.true_expr)
                or ASTOptimizer._expr_has_pointer_or_call(expr.false_expr)
            )
        if isinstance(expr, ast.Index):
            return (
                ASTOptimizer._expr_has_pointer_or_call(expr.array)
                or ASTOptimizer._expr_has_pointer_or_call(expr.index)
            )
        if isinstance(expr, ast.Cast):
            return ASTOptimizer._expr_has_pointer_or_call(expr.expr)
        if isinstance(expr, _MEMBER):
            return ASTOptimizer._expr_has_pointer_or_call(expr.obj)
        return False

    @staticmethod
    def _expr_references_var(expr: ast.Expression, name: str) -> bool:
        """Check if expression tree references a variable by name."""
        if isinstance(expr, ast.Identifier):
            return _idname(expr) == name
        if isinstance(expr, ast.BinaryOp):
            return (ASTOptimizer._expr_references_var(expr.left, name) or
                    ASTOptimizer._expr_references_var(expr.right, name))
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            return ASTOptimizer._expr_references_var(expr.operand, name)
        if isinstance(expr, ast.TernaryOp):
            return (ASTOptimizer._expr_references_var(expr.condition, name) or
                    ASTOptimizer._expr_references_var(expr.true_expr, name) or
                    ASTOptimizer._expr_references_var(expr.false_expr, name))
        if isinstance(expr, _CALL):
            if ASTOptimizer._expr_references_var(expr.func, name):
                return True
            return any(ASTOptimizer._expr_references_var(a, name) for a in _call_args(expr))
        if isinstance(expr, ast.Index):
            return (ASTOptimizer._expr_references_var(expr.array, name) or
                    ASTOptimizer._expr_references_var(expr.index, name))
        if isinstance(expr, ast.Cast):
            return ASTOptimizer._expr_references_var(expr.expr, name)
        if isinstance(expr, _MEMBER):
            return ASTOptimizer._expr_references_var(expr.obj, name)
        return False

    def _get_modified_vars_in_expr(self, expr: ast.Expression) -> set[str]:
        """Collect all variable names modified (assigned, incremented) in an expression."""
        result: set[str] = set()
        if isinstance(expr, ast.BinaryOp):
            if _op(expr) in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
                           "^=", "<<=", ">>="):
                if isinstance(expr.left, ast.Identifier):
                    result.add(_idname(expr.left))
            result.update(self._get_modified_vars_in_expr(expr.left))
            result.update(self._get_modified_vars_in_expr(expr.right))
        elif isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            if _op(expr) in ("++", "--"):
                if isinstance(expr.operand, ast.Identifier):
                    result.add(_idname(expr.operand))
            result.update(self._get_modified_vars_in_expr(expr.operand))
        elif isinstance(expr, ast.TernaryOp):
            result.update(self._get_modified_vars_in_expr(expr.condition))
            result.update(self._get_modified_vars_in_expr(expr.true_expr))
            result.update(self._get_modified_vars_in_expr(expr.false_expr))
        elif isinstance(expr, _CALL):
            for arg in _call_args(expr):
                result.update(self._get_modified_vars_in_expr(arg))
        elif isinstance(expr, ast.Index):
            result.update(self._get_modified_vars_in_expr(expr.array))
            result.update(self._get_modified_vars_in_expr(expr.index))
        elif isinstance(expr, ast.Cast):
            result.update(self._get_modified_vars_in_expr(expr.expr))
        return result

    def _get_modified_vars_in_stmt(self, stmt: ast.Statement) -> set[str]:
        """Collect all variable names modified within a statement tree."""
        result: set[str] = set()
        if isinstance(stmt, ast.CompoundStmt):
            for item in stmt.items:
                if isinstance(item, ast.Declaration):
                    for d in item.declarators or []:
                        if isinstance(d, ast.InitDeclaratorWithInit):
                            result.update(self._get_modified_vars_in_expr(d.init))
                elif isinstance(item, ast.FunctionDef):
                    pass  # nested function: separate scope
                else:
                    result.update(self._get_modified_vars_in_stmt(item))
        elif isinstance(stmt, ast.ExpressionStmt):
            if stmt.expr is not None:
                result.update(self._get_modified_vars_in_expr(stmt.expr))
        elif isinstance(stmt, (ast.IfStmt, ast.IfStmtElse)):
            result.update(self._get_modified_vars_in_expr(stmt.condition))
            result.update(self._get_modified_vars_in_stmt(stmt.then_branch))
            else_b = getattr(stmt, "else_branch", None)
            if else_b is not None:
                result.update(self._get_modified_vars_in_stmt(else_b))
        elif isinstance(stmt, ast.WhileStmt):
            result.update(self._get_modified_vars_in_expr(stmt.condition))
            result.update(self._get_modified_vars_in_stmt(stmt.body))
        elif isinstance(stmt, ast.DoWhileStmt):
            result.update(self._get_modified_vars_in_stmt(stmt.body))
            result.update(self._get_modified_vars_in_expr(stmt.condition))
        elif isinstance(stmt, ast.ForStmt):
            if stmt.init is not None:
                if isinstance(stmt.init, ast.Declaration):
                    for d in stmt.init.declarators or []:
                        if isinstance(d, ast.InitDeclaratorWithInit):
                            result.update(self._get_modified_vars_in_expr(d.init))
                else:
                    result.update(self._get_modified_vars_in_expr(stmt.init))
            if stmt.condition is not None:
                result.update(self._get_modified_vars_in_expr(stmt.condition))
            if stmt.update is not None:
                result.update(self._get_modified_vars_in_expr(stmt.update))
            result.update(self._get_modified_vars_in_stmt(stmt.body))
        elif isinstance(stmt, ast.SwitchStmt):
            result.update(self._get_modified_vars_in_expr(stmt.expr))
            result.update(self._get_modified_vars_in_stmt(stmt.body))
        elif isinstance(stmt, _CASE):
            result.update(self._get_modified_vars_in_stmt(stmt.stmt))
        elif isinstance(stmt, ast.LabelStmt):
            result.update(self._get_modified_vars_in_stmt(stmt.stmt))
        elif isinstance(stmt, ast.ReturnStmtValue):
            result.update(self._get_modified_vars_in_expr(stmt.value))
        return result

    @staticmethod
    def _stmt_has_calls(stmt) -> bool:
        """Check if a statement tree contains any function calls."""
        if isinstance(stmt, ast.CompoundStmt):
            return any(ASTOptimizer._stmt_has_calls(item) for item in stmt.items)
        if isinstance(stmt, ast.ExpressionStmt):
            return stmt.expr is not None and ASTOptimizer._expr_has_calls(stmt.expr)
        if isinstance(stmt, (ast.IfStmt, ast.IfStmtElse)):
            if ASTOptimizer._expr_has_calls(stmt.condition):
                return True
            if ASTOptimizer._stmt_has_calls(stmt.then_branch):
                return True
            else_b = getattr(stmt, "else_branch", None)
            if else_b and ASTOptimizer._stmt_has_calls(else_b):
                return True
            return False
        if isinstance(stmt, ast.WhileStmt):
            return ASTOptimizer._expr_has_calls(stmt.condition) or ASTOptimizer._stmt_has_calls(stmt.body)
        if isinstance(stmt, ast.DoWhileStmt):
            return ASTOptimizer._stmt_has_calls(stmt.body) or ASTOptimizer._expr_has_calls(stmt.condition)
        if isinstance(stmt, ast.ForStmt):
            if stmt.init:
                if isinstance(stmt.init, ast.Declaration):
                    for d in stmt.init.declarators or []:
                        if isinstance(d, ast.InitDeclaratorWithInit) and ASTOptimizer._expr_has_calls(d.init):
                            return True
                elif ASTOptimizer._expr_has_calls(stmt.init):
                    return True
            if stmt.condition and ASTOptimizer._expr_has_calls(stmt.condition):
                return True
            if stmt.update and ASTOptimizer._expr_has_calls(stmt.update):
                return True
            return ASTOptimizer._stmt_has_calls(stmt.body)
        if isinstance(stmt, _CASE):
            return ASTOptimizer._stmt_has_calls(stmt.stmt)
        if isinstance(stmt, ast.LabelStmt):
            return ASTOptimizer._stmt_has_calls(stmt.stmt)
        if isinstance(stmt, ast.ReturnStmtValue):
            return ASTOptimizer._expr_has_calls(stmt.value)
        if isinstance(stmt, ast.SwitchStmt):
            return ASTOptimizer._expr_has_calls(stmt.expr) or ASTOptimizer._stmt_has_calls(stmt.body)
        return False

    @staticmethod
    def _expr_has_calls(expr: ast.Expression) -> bool:
        """Check if an expression tree contains any function calls."""
        if isinstance(expr, _CALL):
            return True
        if isinstance(expr, ast.BinaryOp):
            return ASTOptimizer._expr_has_calls(expr.left) or ASTOptimizer._expr_has_calls(expr.right)
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            return ASTOptimizer._expr_has_calls(expr.operand)
        if isinstance(expr, ast.TernaryOp):
            return (ASTOptimizer._expr_has_calls(expr.condition) or
                    ASTOptimizer._expr_has_calls(expr.true_expr) or
                    ASTOptimizer._expr_has_calls(expr.false_expr))
        if isinstance(expr, ast.Index):
            return ASTOptimizer._expr_has_calls(expr.array) or ASTOptimizer._expr_has_calls(expr.index)
        if isinstance(expr, ast.Cast):
            return ASTOptimizer._expr_has_calls(expr.expr)
        return False

    # === Level 3: Commutative normalization ===

    def _normalize_commutative(self, expr: ast.BinaryOp) -> ast.Expression | None:
        """Sort operands of commutative ops into canonical form.

        Order: Identifier < Complex < IntLiteral.
        This ensures a+5 and 5+a get the same CSE key.
        """
        if _op(expr) not in ("+", "*", "&", "|", "^", "==", "!="):
            return None

        def sort_key(e: ast.Expression) -> tuple:
            if isinstance(e, ast.Identifier):
                return (0, e.name.text)
            if isinstance(e, ast.IntLiteral):
                return (2, _iv(e))
            if isinstance(e, ast.CharLiteral):
                # Char literals sort into the same "constant" bucket as
                # int literals, keyed by codepoint. Must use char_value
                # (not _iv/int_value, which rejects CharLiteral) —
                # mirrors the _expr_key CHR: path below.
                return (2, char_value(e))
            # Complex expression
            k = self._expr_key(e)
            return (1, k if k else "")

        lk = sort_key(expr.left)
        rk = sort_key(expr.right)
        if lk > rk:
            self._stat("commutative_norm")
            self._changed = True
            expr.left, expr.right = expr.right, expr.left
            return expr
        return None

    # === Level 3: Common Subexpression Elimination ===

    def _cse_lookup(self, expr: ast.Expression) -> ast.Expression:
        """Look up expression in CSE cache; return cached copy or cache this one."""
        key = self._expr_key(expr)
        if key is None:
            return expr  # Not a pure expression
        if self._touches_volatile(expr):
            return expr  # Every volatile read must happen

        if key in self._cse_cache:
            self._stat("cse")
            self._changed = True
            return self._cse_cache[key]

        # Cache this expression
        self._cse_cache[key] = expr
        self._cse_deps[key] = self._get_expr_vars(expr)
        return expr

    def _invalidate_cse_for_var(self, name: str) -> None:
        """Invalidate all CSE entries that depend on a variable."""
        to_remove = [k for k, deps in self._cse_deps.items() if name in deps]
        for k in to_remove:
            del self._cse_cache[k]
            del self._cse_deps[k]

    def _clear_all_caches(self) -> None:
        """Clear all CSE and copy propagation caches (for non-linear control flow)."""
        self._cse_cache.clear()
        self._cse_deps.clear()
        self._copies.clear()

    def _invalidate_caches_for_stmt(self, item) -> None:
        """After processing a statement, invalidate caches as needed."""
        if isinstance(item, (ast.LabelStmt,) + _CASE):
            # Non-linear control flow: clear everything
            self._clear_all_caches()
            return

        if isinstance(item, ast.ExpressionStmt) and item.expr is not None:
            self._invalidate_caches_for_expr(item.expr)
        elif isinstance(item, ast.Declaration):
            # Recorded declarator by declarator in _optimize_decl.
            pass
        elif isinstance(item, (ast.IfStmt, ast.IfStmtElse, ast.WhileStmt,
                               ast.DoWhileStmt, ast.ForStmt, ast.SwitchStmt)):
            # Control flow structures: conservatively clear caches
            self._clear_all_caches()
        elif isinstance(item, (ast.ReturnStmt, ast.ReturnStmtValue, ast.GotoStmt)):
            self._clear_all_caches()

    def _snapshot(self):
        return (dict(self._copies), dict(self._cse_cache),
                {k: set(v) for k, v in self._cse_deps.items()})

    def _restore(self, snap) -> None:
        copies, cse, deps = snap
        self._copies = dict(copies)
        self._cse_cache = dict(cse)
        self._cse_deps = {k: set(v) for k, v in deps.items()}

    @staticmethod
    def _declared_names(decl) -> list[str]:
        names = []
        for d in decl.declarators or []:
            decl_ = getattr(d, "declarator", None)
            nm = _declarator_ident(decl_) if decl_ is not None else None
            if nm is not None:
                names.append(nm)
        return names

    def _enter_scope(self, node):
        """Names a block (or a for-init declaration) declares, with the
        types of the same names outside, for _leave_scope."""
        decls = [node] if isinstance(node, ast.Declaration) else [
            i for i in node.items if isinstance(i, ast.Declaration)]
        names = [n for d in decls for n in self._declared_names(d)]
        return [(n, self._var_types.get(n, _MISSING)) for n in names]

    def _leave_scope(self, scope) -> None:
        """The names of a closed block are out of scope: no copy may
        name them (``{ int i = ..; o = i; }  return o;`` must not become
        ``return i``), and an outer variable of the same name gets its
        type back."""
        for name, old in scope or []:
            self._invalidate_copies_for_var(name)
            self._invalidate_cse_for_var(name)
            if old is _MISSING:
                self._var_types.pop(name, None)
            else:
                self._var_types[name] = old

    @staticmethod
    def _decl_is_static(decl) -> bool:
        for sp in decl.decl_specs or []:
            if type(sp).__name__ == "StorageClass":
                if getattr(sp.kw, "text", "") in ("static", "extern",
                                                  "thread_local",
                                                  "_Thread_local"):
                    return True
        return False

    def _note_declarator(self, decl, d) -> None:
        """Level 3: the effect of one declarator, after its initialiser.

        The initialiser runs first, so its side effects (``b = a++``,
        ``b = f()``, ``b = (a = 5)``) kill what they change; then the
        declared name is a new object: every copy and cached expression
        that names it dies (also when it has no initialiser, which
        matters for a block that hides a name of an outer block).
        """
        init = getattr(d, "init", None)
        if isinstance(d, ast.InitDeclaratorWithInit) and init is not None:
            self._invalidate_caches_for_expr(init)
        declr = getattr(d, "declarator", None)
        if declr is None:
            return
        nm = _declarator_ident(declr)
        if nm is None:
            return
        self._var_types[nm] = _decl_type_key(decl.decl_specs, declr)
        self._invalidate_cse_for_var(nm)
        self._invalidate_copies_for_var(nm)
        if not isinstance(d, ast.InitDeclaratorWithInit):
            return
        # A static object is initialised once, not on each entry.
        if isinstance(init, ast.Identifier) and not self._decl_is_static(decl):
            src = _idname(init)
            if src != nm and self._types_compatible_for_copy(nm, src):
                self._copies[nm] = src

    def _invalidate_caches_for_expr(self, expr, conditional: bool = False) -> None:
        """Update the CSE/copy caches for the side effects of ``expr``.

        ``conditional`` is true for a part that may not run (the right
        operand of ``&&`` and ``||``, a branch of ``?:``): it can kill a
        copy but it must not make one.  Every expression node is
        searched, so ``(int)(a++)``, ``t[a++]`` and ``{a++, 1}`` count.
        """
        if expr is None:
            return
        if isinstance(expr, (list, tuple)):
            for e in expr:
                self._invalidate_caches_for_expr(e, conditional)
            return
        if isinstance(expr, ast.BinaryOp):
            op = _op(expr)
            if op in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
                      "^=", "<<=", ">>="):
                left = expr.left
                # operands first, then the store
                if isinstance(left, ast.Index):
                    self._invalidate_caches_for_expr(left.array, conditional)
                    self._invalidate_caches_for_expr(left.index, conditional)
                self._invalidate_caches_for_expr(expr.right, conditional)
                if isinstance(left, ast.Identifier):
                    name = _idname(left)
                    self._invalidate_cse_for_var(name)
                    self._invalidate_copies_for_var(name)
                    # Track simple copy: x = y (only if types are compatible)
                    if (op == "=" and not conditional
                            and isinstance(expr.right, ast.Identifier)
                            and _idname(expr.right) != name
                            and self._types_compatible_for_copy(
                                name, _idname(expr.right))):
                        self._copies[name] = _idname(expr.right)
                elif (isinstance(left, _MEMBER)
                        and isinstance(left.obj, ast.Identifier)
                        and isinstance(left, ast.Member)):
                    # ``s.x = 1`` changes ``s``
                    self._invalidate_cse_for_var(_idname(left.obj))
                    self._invalidate_copies_for_var(_idname(left.obj))
                else:
                    # Pointer/array/member write: clear all caches
                    self._clear_all_caches()
                return
            self._invalidate_caches_for_expr(expr.left, conditional)
            self._invalidate_caches_for_expr(
                expr.right, conditional or op in ("&&", "||"))
        elif isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            if _op(expr) in ("++", "--"):
                if isinstance(expr.operand, ast.Identifier):
                    self._invalidate_cse_for_var(_idname(expr.operand))
                    self._invalidate_copies_for_var(_idname(expr.operand))
                else:
                    # Pointer increment etc.
                    self._clear_all_caches()
                    return
            if _op(expr) != "&":
                self._invalidate_caches_for_expr(expr.operand, conditional)
        elif isinstance(expr, _CALL):
            # Function call: clear entire cache (can modify globals, address-taken vars)
            self._clear_all_caches()
        elif isinstance(expr, ast.StmtExpr):
            self._clear_all_caches()
        elif isinstance(expr, ast.TernaryOp):
            self._invalidate_caches_for_expr(expr.condition, conditional)
            self._invalidate_caches_for_expr(expr.true_expr, True)
            self._invalidate_caches_for_expr(expr.false_expr, True)
        elif isinstance(expr, (ast.SizeofExpr, ast.SizeofType)):
            pass  # not evaluated
        elif isinstance(expr, ast.Identifier):
            pass
        elif _dcfast.is_dataclass(expr) and not isinstance(expr, type):
            # Cast, Index, Member, SequenceExpr, InitializerList,
            # CompoundLiteral, designators: look at every child.
            for f in _dcfast.fields(expr):
                if f.name in ("pos", "location"):
                    continue
                v = getattr(expr, f.name, None)
                if isinstance(v, (list, tuple)) or _dcfast.is_dataclass(v):
                    self._invalidate_caches_for_expr(v, conditional)

    # === Level 3: Copy propagation ===

    def _invalidate_copies_for_var(self, name: str) -> None:
        """Remove copy entries involving a variable (as source or target)."""
        # Remove if name is a target
        self._copies.pop(name, None)
        # Remove entries where name is the source
        to_remove = [k for k, v in self._copies.items() if v == name]
        for k in to_remove:
            del self._copies[k]

    def _types_compatible_for_copy(self, target: str, source: str) -> bool:
        """Whether copy propagation `target <- source` is sound.

        Safe only when both variables have the *identical* resolved
        type key (so the copy performs no implicit conversion and
        rewriting uses of `target` as `source` preserves the type for
        codegen) AND neither has had its address taken (a write through
        a pointer to it could otherwise be missed). Unknown type
        (None key) -> refuse. This is intentionally conservative: a
        false negative is a missed optimization; a false positive is a
        miscompile."""
        if (target in self._address_taken_vars
                or source in self._address_taken_vars):
            return False
        if target in self._vol_names or source in self._vol_names:
            return False
        t1 = self._var_types.get(target)
        t2 = self._var_types.get(source)
        return t1 is not None and t1 == t2

    # === Level 3: Dead store elimination ===

    def _eliminate_dead_stores(self, items: list) -> list:
        """Remove dead stores: consecutive assignments to same variable where first is unused."""
        if len(items) < 2:
            return items

        result = []
        i = 0
        while i < len(items):
            if i + 1 < len(items):
                # Consecutive stores to the same variable where the
                # first is overwritten before any use. `first` may be a
                # plain assignment `x = e;` or a single-init
                # declaration `T x = e;`; `second` is the overwriting
                # assignment `x = e2;`.
                first = items[i]
                second = items[i + 1]
                second_target = self._get_simple_assign_target(second)

                first_target = self._get_simple_assign_target(first)
                first_stripped = None  # set iff first is a declaration
                if first_target is not None:
                    first_rhs = self._get_assign_rhs(first)
                else:
                    ds = self._decl_init_store(first)
                    if ds is not None:
                        first_target, first_rhs, first_stripped = ds
                    else:
                        first_rhs = None

                if (first_target is not None and second_target is not None
                        and first_target == second_target):
                    second_rhs = self._get_assign_rhs(second)
                    if (first_rhs is not None
                            and not self._expr_is_impure(first_rhs)
                            and first_target not in self._vol_names
                            and second_rhs is not None
                            and not self._expr_references_var(second_rhs, first_target)
                            and not self._expr_has_pointer_or_call(second_rhs)):
                        # Dead store. We're conservative when the second
                        # RHS contains a pointer dereference or function
                        # call — either could observe the first store
                        # via aliasing (e.g. `b = a; b = *p;` where p
                        # points to b).
                        self._stat("dead_store")
                        self._changed = True
                        if first_stripped is not None:
                            # Declaration: keep it (the variable must
                            # stay declared/scoped), drop only the dead
                            # initializer.
                            result.append(first_stripped)
                        i += 1  # skip the original first store
                        continue

            result.append(items[i])
            i += 1
        return result

    @staticmethod
    def _get_simple_assign_target(item) -> str | None:
        """If item is `x = expr;`, return 'x'. Otherwise None."""
        if not isinstance(item, ast.ExpressionStmt):
            return None
        expr = item.expr
        if not isinstance(expr, ast.BinaryOp) or _op(expr) != "=":
            return None
        if isinstance(expr.left, ast.Identifier):
            return _idname(expr.left)
        return None

    @staticmethod
    def _get_assign_rhs(item) -> ast.Expression | None:
        """Get the RHS of a simple assignment statement."""
        if not isinstance(item, ast.ExpressionStmt):
            return None
        expr = item.expr
        if not isinstance(expr, ast.BinaryOp) or _op(expr) != "=":
            return None
        return expr.right

    @staticmethod
    def _decl_init_store(item):
        """If `item` is `T x = expr;` — a Declaration with exactly one
        InitDeclaratorWithInit naming a plain identifier, not declared
        `volatile` — return ``(name, init_expr, decl_without_init)``.
        The returned declaration keeps the declarator so the variable
        stays declared and scoped; only the (dead) initializer is
        dropped. Otherwise None."""
        if not isinstance(item, ast.Declaration):
            return None
        decls = item.declarators or []
        if len(decls) != 1 or not isinstance(decls[0], ast.InitDeclaratorWithInit):
            return None
        for sp in item.decl_specs or []:
            if (isinstance(sp, ast.TypeQualifier)
                    and getattr(sp.kw, "text", "") == "volatile"):
                return None  # a volatile write must not be elided
        d = decls[0]
        name = _declarator_ident(d.declarator)
        if name is None:
            return None
        stripped = ast.Declaration(
            decl_specs=item.decl_specs,
            declarators=[ast.InitDeclarator(declarator=d.declarator, pos=d.pos)],
            pos=item.pos,
        )
        return name, d.init, stripped

    # === Level 3: Loop unrolling ===

    @staticmethod
    def _contains_flow_control(node) -> bool:
        """Find jumps and labels in nested statements, including switches."""
        stack = [node]
        while stack:
            x = stack.pop()
            if isinstance(x, list):
                stack.extend(x)
                continue
            if not _is_node(x):
                continue
            if isinstance(x, _FLOW_NODES):
                return True
            for f in _fields(x):
                stack.append(getattr(x, f, None))
        return False

    dead_test = True
    loop_unroll = True
    speed_unroll = False
    empty_loop_fold = True

    # Ordinary integer counters. Use the smaller of the counter and int limits.
    _FOLD_TYPES = frozenset((
        "int", "unsigned", "int unsigned", "short", "int short",
        "short unsigned", "int short unsigned", "long", "int long",
        "long unsigned", "int long unsigned", "long long",
        "long long unsigned", "int long long", "int long long unsigned"))

    _global_types: dict = {}

    # Names of the functions under optnone (docs/optnone.md): the walk
    # leaves the body of each one as it is written.
    optnone: frozenset = frozenset()

    def _counter_limit(self, key):
        if key in ("char unsigned", "char signed", "char"):
            size = self.type_config.char_size
            return (1 << (8 * size - (key != "char unsigned"))) - 1
        if key not in self._FOLD_TYPES:
            return None
        if "short" in key:
            return min(self.type_config.int_max, (1 << (8 * self.type_config.short_size - 1)) - 1)
        return self.type_config.int_max

    def _try_empty_loop(self, stmt):
        """``for (v = c1; v < c2; v += c) ;`` with constant bounds, a
        non-volatile counter of an integer type and an empty body becomes
        ``v = final;``, where ``final`` is the value that ends the loop."""
        if not self.empty_loop_fold or not self._is_empty_stmt(stmt.body):
            return None
        init = stmt.init
        if isinstance(init, ast.ExpressionStmt):
            init = init.expr
        if not (isinstance(init, ast.BinaryOp) and _op(init) == "="
                and isinstance(init.left, ast.Identifier)
                and isinstance(init.right, ast.IntLiteral)):
            return None
        name = _idname(init.left)
        start = _iv(init.right)
        cond, upd = stmt.condition, stmt.update
        if not (isinstance(cond, ast.BinaryOp)
                and isinstance(cond.left, ast.Identifier)
                and _idname(cond.left) == name
                and isinstance(cond.right, ast.IntLiteral)):
            return None
        end = _iv(cond.right)
        if (isinstance(upd, (ast.UnaryOp, ast.PostfixOp))
                and _op(upd) == "++"
                and isinstance(upd.operand, ast.Identifier)
                and _idname(upd.operand) == name):
            step = 1
        elif (isinstance(upd, ast.BinaryOp) and _op(upd) == "+="
                and isinstance(upd.left, ast.Identifier)
                and _idname(upd.left) == name
                and isinstance(upd.right, ast.IntLiteral)):
            step = _iv(upd.right)
        else:
            return None
        if step is None or start is None or end is None or step <= 0:
            return None
        if self._touches_volatile(cond.left):
            return None
        if name in self._var_types:
            tkey = self._var_types[name]
        else:
            tkey = self._global_types.get(name)
        limit = self._counter_limit(tkey)
        if tkey not in self._FOLD_TYPES or not (0 <= start <= limit and 0 <= end <= limit):
            return None
        cmp_op = _op(cond)
        if cmp_op == "<":
            n = max(0, (end - start + step - 1) // step)
        elif cmp_op == "<=":
            n = max(0, (end - start + step) // step)
        elif cmp_op == "!=":
            if end < start or (end - start) % step:
                return None
            n = (end - start) // step
        else:
            return None
        final = start + n * step
        if final > limit:
            return None
        self._stat("empty_loop_fold")
        self._changed = True
        return ast.CompoundStmt(items=[ast.ExpressionStmt(expr=_binop(
            "=", make_identifier(name), make_int_lit(final)))])

    # ---- a short counted loop (docs/k2_code_size.md)

    def _unroll_declared(self, stmt):
        """Keep the counter in its own block and preserve any outer name."""
        decl = stmt.init
        if len(decl.declarators or ()) != 1:
            return None
        d = decl.declarators[0]
        if (not isinstance(d, ast.InitDeclaratorWithInit)
                or not isinstance(d.init, ast.IntLiteral)
                or not all(isinstance(s, ast.BasicTypeSpec) for s in decl.decl_specs)
                or _decl_type_key(decl.decl_specs, d.declarator) != "int"):
            return None
        name = _declarator_ident(d.declarator)
        if not name or name in self._var_types or name in self._global_types:
            return None
        view = copy.copy(stmt)
        view.init = _binop("=", make_identifier(name), d.init)
        snap = self._snapshot()
        self._var_types[name] = "int"
        try:
            result = self._try_loop_unroll(view, scoped_counter=True)
        finally:
            self._restore(snap)
            self._var_types.pop(name, None)
        if result is not None:
            result.items.insert(0, decl)
        return result

    def _try_loop_unroll(self, stmt, *, scoped_counter=False):
        """Copy a short counted loop only within the target expansion budget.

        Preserve the exit value. A counter cannot escape or change in the body.
        """
        folded = self._try_empty_loop(stmt)
        if folded is not None:
            return folded
        if not self.loop_unroll:
            return None
        if isinstance(stmt.init, ast.Declaration):
            return self._unroll_declared(stmt) if self.unroll_declarations else None
        # A short loop that is the whole body of another loop is the only
        # place that the caller never visits (it visits the items of a
        # block).  It is unrolled first, in place.
        if isinstance(stmt.body, ast.ForStmt):
            inner = self._try_loop_unroll(stmt.body)
            if inner is not None:
                stmt.body = inner
        init = stmt.init
        view = stmt
        name = None
        if isinstance(init, ast.ExpressionStmt):
            init = init.expr
            view = copy.copy(stmt)
            view.init = init
        if (isinstance(init, ast.BinaryOp) and _op(init) == "="
                and isinstance(init.left, ast.Identifier)
                and isinstance(init.right, ast.IntLiteral)):
            name = _idname(init.left)
            start = _iv(init.right)
        else:
            return None                 # the declaration form: left alone
        cond, upd = stmt.condition, stmt.update
        if not (isinstance(cond, ast.BinaryOp)
                and isinstance(cond.left, ast.Identifier)
                and _idname(cond.left) == name
                and isinstance(cond.right, ast.IntLiteral)):
            return None
        end = _iv(cond.right)
        if (isinstance(upd, (ast.UnaryOp, ast.PostfixOp))
                and _op(upd) in ("++", "--")
                and isinstance(upd.operand, ast.Identifier)
                and _idname(upd.operand) == name):
            step = 1 if _op(upd) == "++" else -1
        elif (isinstance(upd, ast.BinaryOp) and _op(upd) == "+="
                and isinstance(upd.left, ast.Identifier)
                and _idname(upd.left) == name
                and isinstance(upd.right, ast.IntLiteral)):
            step = _iv(upd.right)
        else:
            return None
        down = (self.speed_unroll and step == -1 and _op(upd) == "--"
                and _op(cond) in (">=", ">") and not int_flags(cond.right)[2])
        if step is None or (step <= 0 and not down) or min(start, end) < 0:
            return None
        if name in self._address_taken_vars:
            return None
        if self._touches_volatile(cond.left):
            return None                 # every read of a volatile counts
        if name in self._get_modified_vars_in_stmt(stmt.body):
            return None
        cmp_op = _op(cond)
        if down:
            n = start - end + int(cmp_op == ">=")
        elif cmp_op == "<":
            n = max(0, (end - start + step - 1) // step)
        elif cmp_op == "<=":
            n = max(0, (end - start + step) // step)
        elif cmp_op == "!=":
            if (end - start) % step:
                return None
            n = max(0, (end - start) // step)
        else:
            return None
        if not 1 <= n <= (16 if self.speed_unroll else 4):
            return None
        body = stmt.body
        stmts = self._get_flat_stmts(body)
        scoped = stmts is None and self.speed_unroll and isinstance(body, ast.CompoundStmt)
        if scoped:
            # Keep the block around each iteration so initialized scalar
            # temporaries have their original lifetime and scope.
            stmts = body.items
            for st in stmts:
                if not isinstance(st, ast.Declaration):
                    if not isinstance(st, ast.ExpressionStmt) or _has_declaration(st):
                        return None
                    continue
                if any(isinstance(x, ast.StorageClass) for x in st.decl_specs):
                    return None
                for d in st.declarators or []:
                    dd = d.declarator
                    var = getattr(getattr(dd, "name", None), "text", None)
                    if (not var or var == name or var in self._address_taken_vars
                            or _decl_type_key(st.decl_specs, dd) not in
                            ("int", "short", "unsigned", "int unsigned", "char unsigned")
                            or getattr(d, "init", None) is None):
                        return None
        if (stmts is None or len(stmts) > 40 or self._contains_flow_control(body)
                or not scoped and _has_declaration(body)):
            return None
        if n > 4 and not scoped:
            for st in stmts:
                if isinstance(st, ast.ExpressionStmt):
                    continue
                if not isinstance(st, (ast.IfStmt, ast.IfStmtElse)):
                    return None
                # Replicate a branch only if the induction constant can
                # simplify its predicate. Preserve register-resident loops
                # whose condition only depends on a running result.
                pending = [st.condition]
                while pending:
                    x = pending.pop()
                    if isinstance(x, ast.Identifier) and _idname(x) == name:
                        break
                    pending.extend(children(x))
                else:
                    return None
        if scoped:
            stmts = [body]
        # an inner short loop is unrolled first: the size of the outer
        # decision then counts the folded inner copies
        stmts = [self._try_loop_unroll(x) or x
                 if isinstance(x, ast.ForStmt) else x for x in stmts]
        nodes, calls = _size_of_tree(stmts)
        if n > 1 and calls:
            if not self.speed_unroll or n > 8:
                return None
            # Inline assembly, statement expressions and opaque counters
            # cannot be cloned safely. Only ordinary C calls are eligible.
            pending = list(stmts)
            while pending:
                node = pending.pop()
                if type(node).__name__ in ("AsmStmt", "AsmDeclaration", "StmtExpr"):
                    return None
                pending.extend(children(node))
        type_key = self._var_types.get(name, self._global_types.get(name))
        if self.speed_unroll:
            seen = set()
            while type_key in self._unroll_aliases and type_key not in seen:
                seen.add(type_key)
                type_key = self._unroll_aliases[type_key]
        kind = {"int": "s", "short": "s", "int short": "s",
                "unsigned": "u", "int unsigned": "u",
                "char unsigned": "c"}.get(type_key)
        final = start + n * step
        if down and kind != "s":
            return None
        limit = self._counter_limit(type_key)
        if limit is None or max(start, final, end) > limit:
            return None
        if (self.speed_unroll and kind is None) or (calls and name in self._global_types):
            return None
        if kind is not None and _has_type_use(stmts):
            kind = None         # sizeof(v), _Generic(v): the type matters
        if (kind is None and name not in self._var_types
                and _size_of_tree(stmts)[1]):
            return None         # a call can change a global counter
        items: list = []
        for i in range(n):
            val = start + i * step
            if kind is None or scoped_counter:
                items.append(ast.ExpressionStmt(expr=_binop(
                    "=", make_identifier(name), make_int_lit(val))))
            for st in stmts:
                st = copy.deepcopy(st)
                if kind is not None and not scoped_counter:
                    st = _subst_name(st, name, val, kind == "u")
                items.append(st)
        if not scoped_counter:
            items.append(ast.ExpressionStmt(expr=_binop(
                "=", make_identifier(name), make_int_lit(final))))
        result = ast.CompoundStmt(items=items)
        # Fold constant indices and compare the resulting size with
        # the expansion budget for the selected optimization mode.
        snap = self._snapshot()
        self._optimize_stmt(result)
        slack = self.unroll_slack
        if self.speed_unroll and kind is not None:
            slack = self.speed_unroll_slack
        if self.debug_unroll and self.unroll_cost:
            import sys
            print(f"unroll {name} kind={kind}: cost {self.unroll_cost(result)} against "
                  f"{self.unroll_cost(stmt)} (slack {slack})",
                  file=sys.stderr)
        if self.unroll_cost and self.unroll_cost(result) > self.unroll_cost(stmt) + slack:
            self._restore(snap)
            return None
        self._stat("loop_unroll")
        self._changed = True
        return result

    # ---- an if with nothing to do (docs/dead_test.md)

    def _is_empty_stmt(self, stmt) -> bool:
        """No code: ``;``, or a block of such statements."""
        if isinstance(stmt, ast.EmptyStmt):
            return True
        return (isinstance(stmt, ast.CompoundStmt)
                and all(self._is_empty_stmt(i) for i in stmt.items or []))

    def _dead_if(self, stmt) -> bool:
        """``if (c) ;`` where c has no side effect and reads no volatile
        object.  A call, an assignment, ``++`` and a volatile access make
        the test a statement of its own."""
        if isinstance(stmt, ast.IfStmt):
            pass
        elif isinstance(stmt, ast.IfStmtElse):
            if not self._is_empty_stmt(stmt.else_branch):
                return False
        else:
            return False
        return (self._is_empty_stmt(stmt.then_branch)
                and self._known_pure(stmt.condition)
                and not self._expr_is_impure(stmt.condition))

    def _known_pure(self, e) -> bool:
        """True only for node types known to have no side effect.  The
        uc_core test has no case for a comma expression, a statement
        expression and other node types and calls them pure, so a
        positive list is used here."""
        if isinstance(e, (ast.Identifier, ast.IntLiteral, ast.CharLiteral,
                          ast.FloatLiteral, ast.StringLiteral)):
            return True
        if isinstance(e, (ast.UnaryOp, ast.PostfixOp)):
            op = e.op.text if hasattr(e.op, "text") else e.op
            return op not in ("++", "--") and self._known_pure(e.operand)
        if isinstance(e, ast.BinaryOp):
            op = e.op.text if hasattr(e.op, "text") else e.op
            return (op not in ("=", "+=", "-=", "*=", "/=", "%=", "&=",
                               "|=", "^=", "<<=", ">>=", ",")
                    and self._known_pure(e.left) and self._known_pure(e.right))
        if isinstance(e, ast.TernaryOp):
            return all(self._known_pure(x) for x in
                       (e.condition, e.true_expr, e.false_expr))
        if isinstance(e, ast.Cast):
            return self._known_pure(e.expr)
        if isinstance(e, ast.Index):
            return self._known_pure(e.array) and self._known_pure(e.index)
        if isinstance(e, (ast.Member, ast.ArrowMember)):
            return self._known_pure(e.obj)
        return False

    def _never_entered(self, stmt):
        """Discard zero-trip statements before expanding the body to assembly.

        Retain possible side entries, declarations, calls and opaque assembly.
        A for initializer must still execute, so require an empty one.
        """
        if not self.speed_unroll:
            return False
        if (isinstance(stmt, ast.ForStmt)
                and (stmt.init is None or isinstance(stmt.init, ast.EmptyStmt))):
            code = [stmt.body, stmt.update]
        elif isinstance(stmt, ast.IfStmt) and not getattr(stmt, "else_branch", None):
            code = stmt.then_branch
        else:
            return False
        return (isinstance(stmt.condition, ast.IntLiteral) and _iv(stmt.condition) == 0
                and not self._contains_flow_control(code) and not _has_declaration(code)
                and not _size_of_tree(code)[1])

    @staticmethod
    def _get_flat_stmts(body) -> list | None:
        """Get flat list of statements from a loop body. Returns None if not flattenable."""
        if isinstance(body, ast.CompoundStmt):
            # All items must be statements (no declarations) for the
            # unroll to preserve scoping.
            result = []
            for item in body.items:
                if isinstance(item, (ast.Declaration, ast.FunctionDef)):
                    return None
                result.append(item)
            return result
        # A single non-compound, non-declaration statement body.
        if not isinstance(body, (ast.Declaration, ast.FunctionDef)):
            return [body]
        return None

    @staticmethod
    def _log2_if_power_of_2(n: int) -> int | None:
        """Return log2(n) if n is a power of 2, else None."""
        if n <= 0 or (n & (n - 1)) != 0:
            return None
        return n.bit_length() - 1

    @staticmethod
    def _is_same_identifier(a: ast.Expression, b: ast.Expression) -> bool:
        """Check if two expressions are the same simple identifier."""
        return (isinstance(a, ast.Identifier) and isinstance(b, ast.Identifier)
                and _idname(a) == _idname(b))

    def _literal_mask(self, lit):
        return (1 << self._bits(self._literal_type(lit)[0])) - 1

    def _sizeof_type(self, t) -> int | None:
        """Compute sizeof(type) at compile time on the declarator-shape AST.

        ``t`` is a ``TypeName`` (decl_specs only) or
        ``TypeNameWithDeclarator`` (decl_specs + abstract declarator).
        Returns ``None`` for shapes the optimizer can't size statically
        (typeof, _BitInt, structs/enums by reference, arrays of unknown
        bound, etc.) so the host's backend can compute them with full
        type info at codegen time.
        """
        if isinstance(t, ast.TypeName):
            return self._sizeof_decl_specs(t.decl_specs)
        if isinstance(t, ast.TypeNameWithDeclarator):
            inner = self._sizeof_decl_specs(t.decl_specs)
            if inner is None:
                return None
            return self._wrap_abstract_declarator_size(t.declarator, inner)
        return None

    def _sizeof_decl_specs(self, decl_specs) -> int | None:
        """Walk a decl_specs list and compute size of the resulting base type."""
        type_keywords: list[str] = []
        for spec in decl_specs or []:
            if isinstance(spec, ast.BasicTypeSpec):
                kw = spec.kw.text
                if kw not in ("signed", "__signed", "__signed__", "unsigned"):
                    type_keywords.append(kw)
            elif isinstance(spec, ast.TypedefNameSpec):
                # Typedef'd name — would need a typedef table to resolve;
                # the optimizer doesn't carry one. Skip.
                return None
            elif isinstance(spec, (ast.StorageClass, ast.TypeQualifier,
                                   ast.AlignasType, ast.AlignasValue)):
                continue
            else:
                # Struct/Enum/Typeof/BitInt — punt.
                return None
        name = self._reduce_type_keywords(type_keywords)
        if name is None:
            return None
        return self.type_config.sizeof_basic(name)

    @staticmethod
    def _reduce_type_keywords(keywords: list[str]) -> str | None:
        if not keywords:
            return "int"  # bare ``signed`` / ``unsigned``
        long_count = keywords.count("long")
        keywords_no_long = [k for k in keywords if k != "long"]
        if "void" in keywords:
            return "void"
        if "double" in keywords:
            return "long double" if long_count else "double"
        if "float" in keywords:
            return "float"
        if "char" in keywords:
            return "char"
        if "short" in keywords:
            return "short"
        if "bool" in keywords or "_Bool" in keywords:
            return "bool"
        if long_count >= 2:
            return "long long"
        if long_count == 1:
            return "long"
        if keywords_no_long:
            return keywords_no_long[0]
        return "int"

    def _wrap_abstract_declarator_size(self, node, inner: int) -> int | None:
        """Compute sizeof for an abstract declarator chain wrapping a base size.

        Abstract pointers contribute ``ptr_size``; abstract arrays
        multiply by the constant size (or return None if the size is
        not a constant); abstract function declarators yield a function
        pointer size at the C decay rule.
        """
        if isinstance(node, ast.AbstractPointer):
            # outermost is a pointer chain — sizeof is one pointer per
            # level. Count the levels in the pointer list.
            return self.type_config.ptr_size
        if isinstance(node, ast.AbstractPointerInner):
            return self.type_config.ptr_size
        # Arrays / fn declarators on abstract types — punt.
        return None

    def _stat(self, name: str) -> None:
        self.stats[name] = self.stats.get(name, 0) + 1


# ---- declarator-shape AST helpers ------------------------------------------


def _function_param_names(declarator) -> list[str]:
    """From a FunctionDef.declarator chain, yield each parameter's IDENT name.

    Auto-AST shape: the outermost declarator is an ``FnDeclarator`` (or
    ``FnDeclaratorEmpty`` for ``()`` / ``(void)``); its ``params`` field
    is either a list of ``ParamDecl`` / ``ParamDeclAbstract`` /
    ``ParamDeclTypeOnly`` or a ``VariadicParams`` wrapping that list.
    """
    fn = _outermost_fn_declarator(declarator)
    if fn is None:
        return []
    if isinstance(fn, ast.FnDeclaratorEmpty):
        return []
    params = fn.params
    if isinstance(params, ast.VariadicParams):
        params = params.params
    out: list[str] = []
    for p in params or []:
        if isinstance(p, ast.ParamDecl):
            name = _declarator_ident(p.declarator)
            if name is not None:
                out.append(name)
    return out


def _function_param_typekeys(declarator) -> list[tuple[str, str | None]]:
    """Like _function_param_names, but also the conservative
    copy-prop type key for each parameter (see _decl_type_key)."""
    fn = _outermost_fn_declarator(declarator)
    if fn is None or isinstance(fn, ast.FnDeclaratorEmpty):
        return []
    params = fn.params
    if isinstance(params, ast.VariadicParams):
        params = params.params
    out: list[tuple[str, str | None]] = []
    for p in params or []:
        if isinstance(p, ast.ParamDecl):
            name = _declarator_ident(p.declarator)
            if name is not None:
                out.append((name, _decl_type_key(p.decl_specs, p.declarator)))
    return out


def _outermost_fn_declarator(node):
    """Walk through PointerDeclarator wraps to find the outermost
    FnDeclarator / FnDeclaratorEmpty (or None if not a function)."""
    while node is not None:
        if isinstance(node, (ast.FnDeclarator, ast.FnDeclaratorEmpty)):
            return node
        if isinstance(node, ast.PointerDeclarator):
            node = node.inner
            continue
        if isinstance(node, ast.GroupDeclarator):
            node = node.inner
            continue
        return None
    return None


def _string_literal_byte_length(node) -> int | None:
    """Compute the decoded byte length of a string-literal AST node.

    Returns ``None`` for non-string operands or wide strings (we don't
    track wchar_t size in the TypeConfig so codegen handles those).
    """
    # The grammar's <string_literal> non-terminal is annotated as a
    # list of <string_piece> StringLiteral nodes — adjacent C string
    # literals concatenate. A single piece comes through as the bare
    # StringLiteral; multiple pieces as a list.
    if isinstance(node, ast.StringLiteral):
        return _decoded_string_len(node)
    if isinstance(node, list) and all(isinstance(p, ast.StringLiteral) for p in node):
        total = 0
        for p in node:
            n = _decoded_string_len(p)
            if n is None:
                return None
            total += n
        return total
    return None


def _decoded_string_len(lit) -> int | None:
    """Length of a StringLiteral's decoded payload (in bytes for narrow
    strings; ``None`` for wide / u8 / u / U / L variants we don't size)."""
    text = lit.value.text
    # Strip encoding prefix. u8 narrow stays bytes; u/U/L are wide.
    if text.startswith("u8"):
        text = text[2:]
    elif text.startswith(("u", "U", "L")):
        return None
    assert text.startswith('"') and text.endswith('"'), f"bad string lit {lit.value.text!r}"
    body = text[1:-1]
    n = 0
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            # One escape consumes (up to) two source chars and contributes
            # one byte. \xNN / \NNN escapes consume more but we don't
            # parse those fully here — approximate by 2 chars / 1 byte.
            i += 2
            n += 1
            continue
        i += 1
        n += 1
    return n


def _declarator_ident(node) -> str | None:
    """The innermost ``Declarator(name=IDENT)`` of a declarator chain."""
    while node is not None:
        if isinstance(node, ast.Declarator):
            return node.name.text
        for attr in ("inner",):
            sub = getattr(node, attr, None)
            if sub is not None:
                node = sub
                break
        else:
            return None
    return None

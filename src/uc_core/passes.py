"""Run optional C passes before instruction selection.

A conventional target can use the static linkage rules below. A target
with extra entry points can supply roots or use its own CallTransforms
subclass. The caller selects every optional transformation.
"""

from . import ast, call_eval, deadstore, empty_calls, known_args, loop_eval, ptrconst
from .codegen_helpers import (decl_storage_class, function_name,
                              function_param_names, function_params, resolve_type_from_decl)
from .interprocedural import CallTransforms
from .program_scan import scan_program
from .volatility import children

PASSES = frozenset({"empty-call", "known-args", "loop-eval", "call-eval",
                    "inline", "dead-functions", "dead-store", "ptr-const"})


def ordinary_unit(unit):
    """Reject extensions that can introduce implicit calls or observable stores."""
    top = {id(item) for item in unit.items}
    pending = [unit]
    while pending:
        node = pending.pop()
        pending.extend(children(node, skip_params=False))
        if isinstance(node, (ast.AsmDeclaration, ast.AsmStmt, ast.StmtExpr)):
            return False
        if ("Atomic" in type(node).__name__ or getattr(node, "text", None) == "_Atomic"
                or getattr(getattr(node, "kw", None), "text", None) == "_Atomic"):
            return False
        if isinstance(node, ast.FunctionDef) and id(node) not in top:
            return False
    return not getattr(unit, "_vector_typedef_names", None)


class StaticCalls(CallTransforms):
    """Restrict inlining to private integer functions with no hidden inputs."""

    whole_program = False
    dbg_note = dbg_carry = None
    enum_fixed_tags = frozenset()

    def __init__(self, config, roots, skip, cost):
        self.type_config = config
        self.naked = set(roots)
        self.optnone = set(skip)
        self.cost = cost
        self.indirect_call_sigs = {}
        self.func_signatures = {}
        self.address_taken = set()
        self.call_graph = {}

    def build_call_graph(self, unit):
        self.is_static = {function_name(f): decl_storage_class(f.decl_specs) == "static"
                          for f in unit.items if isinstance(f, ast.FunctionDef) and f.body}
        self.has_body = set(self.is_static)
        scan = scan_program(unit, function_name)
        self.address_taken = scan.value_refs & self.has_body
        self.call_graph = {k: refs & self.has_body for k, refs in scan.body_names.items()}

    def inline_cost_allows(self, func, calls):
        if self.cost is None or not self.cost(func, calls):
            return False
        _, t = resolve_type_from_decl(func.decl_specs, func.declarator)
        if t.kind != "function" or any(
                p.kind != "basic" or p.name not in ("int", "short", "long", "char")
                or p.is_volatile or p.is_atomic or p.bit_width
                for p in [t.return_type, *t.param_types]):
            return False
        params = set(function_param_names(func))
        return all(not isinstance(n, ast.Identifier) or n.name.text in params
                   for n in known_args.walk(func.body))


def run(unit, optimizer, enabled, *, roots=(), skip=(), inline_cost=None):
    """Apply selected passes. Preserve the interface of every external function."""
    enabled = set(enabled)
    if enabled - PASSES:
        raise ValueError(sorted(enabled - PASSES))
    if not enabled or not ordinary_unit(unit):
        return unit
    config = optimizer.type_config
    skip = set(skip) | set(optimizer.optnone)
    roots = set(roots) | skip
    graph = StaticCalls(config, roots, skip, inline_cost)
    graph.build_call_graph(unit)
    keep = roots | graph.address_taken | {n for n, private in graph.is_static.items() if not private}
    if "empty-call" in enabled and empty_calls.run(unit, keep=keep, skip=skip):
        unit = optimizer.optimize(unit)
    if "loop-eval" in enabled:
        loop_eval.run(unit, optimizer, skip)
    if "call-eval" in enabled:
        call_eval.run(unit, optimizer, skip)
    if "known-args" in enabled and not skip:
        known_args.run(unit, keep, config)
    if "inline" in enabled:
        unit, _ = graph.inline_functions(unit)
    if "dead-functions" in enabled:
        graph.build_call_graph(unit)
        graph.eliminate_dead_functions(unit)
    if "ptr-const" in enabled and not skip and not keep.difference({"main"}):
        ptrconst.run(unit, name_of=function_name, params_of=function_params)
        ptrconst.fold_arrow_of_address(unit)
    if "dead-store" in enabled:
        deadstore.run(unit, skip=skip)
    return unit

"""Portable optimization checks for two targets with different int widths."""

from copy import deepcopy

import pytest

from uc_core import ast, ast_legacy as lt, integer_types, passes
from uc_core._const import int_value
from uc_core.ast_optimizer import ASTOptimizer
from uc_core.codegen_helpers import function_params
from uc_core.frontend import parse
from uc_core.loop_ir import Unsupported
from uc_core.loop_lower import LoopTypes, feedback
from uc_core.type_config import WATCOM_FLAT32, Z80_CPM


@pytest.fixture(params=[Z80_CPM, WATCOM_FLAT32], ids=["int16", "int32"])
def config(request):
    return request.param


def program(code):
    return parse(code, "input.c")


def result(code, config):
    unit = program(f"int f(void) {{ return {code}; }}")
    ASTOptimizer(3, type_config=config).optimize(unit)
    return unit.items[0].body.items[0].value


def test_c_literal_types_and_usual_conversions(config):
    def classify(text):
        node = program(f"int f(void) {{ return {text}; }}").items[0].body.items[0].value
        return integer_types.classify(node, config)

    small = config.int_size == 2
    assert classify("65535") == (65535, "long" if small else "int", True)
    assert classify("0xffff") == (65535, "int", not small)
    assert classify("0xffffffff") == (4294967295, "long" if small else "int", False)
    assert classify("18446744073709551616ULL") is None
    assert integer_types.promote(config, "short", True) == ("int", small)
    assert integer_types.common_type(config, ("int", True), ("long", False)) == ("long", not small)
    assert int_value(result("-1LL < 4294967295u", config)) == 1
    assert int_value(result("-8 / 8u", config)) == config.uint_max // 8
    assert int_value(result("65535u + 1", config)) == (0 if small else 65536)


def test_keep_type_of_nonconstant_expressions(config):
    unit = program("""
        int a(int x) { return x / 8u; }
        int b(int x) { return 1 ? x : 0u; }
        int c(unsigned x) { return x * 0; }
    """)
    before = deepcopy(unit)
    ASTOptimizer(3, type_config=config).optimize(unit)
    assert unit == before


def test_wrap_can_prevent_loop_exit(config):
    unit = program("""
        int main(void) {
            unsigned char i;
            int sum = 0;
            for (i = 254; i < 256; ++i) sum += i;
            return sum;
        }
    """)
    ASTOptimizer(3, type_config=config).optimize(unit)
    assert any(isinstance(x, ast.ForStmt) for x in unit.items[0].body.items)


def test_eval_uses_the_target_width(config):
    unit = program("""
        static unsigned f(unsigned x) { return x + 1u; }
        int main(void) { return f(65535u); }
    """)
    opt = ASTOptimizer(3, type_config=config)
    passes.run(unit, opt, {"call-eval"})
    assert opt.stats["evaluated_call"] == 1
    assert int_value(unit.items[-1].body.items[0].value) == (0 if config.int_size == 2 else 65536)


def test_keep_external_and_escaped_interfaces(config):
    unit = program("""
        static int local(int a) { return a + 7; }
        static int indirect(int a) { return a + 7; }
        int (*hook)(int) = indirect;
        int api(int a) { return a + 7; }
        int main(void) { return api(2) + local(2) + indirect(2); }
    """)
    passes.run(unit, ASTOptimizer(3, config), {"known-args"})
    assert [len(function_params(fn)) for fn in unit.items
            if isinstance(fn, ast.FunctionDef) and fn.name != "main"] == [0, 1, 1]


def test_reachability_and_inline_cost(config):
    src = """
        static int used(int a) { return a + 1; }
        static int unused(int a) { return a; }
        static int root(int a) { return a; }
        int api(int i) { return used(i); }
    """
    for allow in (True, False):
        unit = program(src)
        unit.marker = object()
        marker = unit.marker
        unit = passes.run(unit, ASTOptimizer(3, config), {"inline", "dead-functions"},
                          roots={"root"}, inline_cost=lambda f, calls: allow)
        assert unit.marker is marker
        assert [fn.name for fn in unit.items] == ([] if allow else ["used"]) + ["root", "api"]


def test_keep_volatile_effects_and_opaque_calls(config):
    unit = program("""
        static volatile int v;
        static int read_v(void) { return v; }
        int main(void) { return read_v(); }
    """)
    before = deepcopy(unit)
    passes.run(unit, ASTOptimizer(3, config), {"call-eval", "empty-call", "dead-store"})
    assert unit == before
    unit = program("static void empty(void) {} int main(void) { empty(); return 0; }")
    before = deepcopy(unit)
    passes.run(unit, ASTOptimizer(3, config), {"empty-call"}, skip={"main"})
    assert unit == before


@pytest.mark.parametrize("temporary,accepted", [
    ("unsigned char", True), ("int", True), ("signed char", False), ("volatile int", False),
])
def test_masked_temporary(config, temporary, accepted):
    unit = program(f"""
        void f(unsigned char state) {{
            for (int i=0; i<8; ++i) {{
                {temporary} saved = state & 128;
                state <<= 1;
                if (saved) state ^= 37;
            }}
        }}
    """)
    stmt = unit.items[0].body.items[0]
    types = LoopTypes(config, {"state": lt.BasicType(name="char", is_signed=False)}.get,
                      ast.resolved_to_legacy, ast.resolved_to_legacy)
    if accepted:
        assert feedback(types, stmt) == ("state", None, 8, 8, False, 37)
    else:
        with pytest.raises(Unsupported):
            feedback(types, stmt)


def test_decline_predicate_above_promoted_width(config):
    unit = program("""
        void f(unsigned char state) {
            for (int i = 0; i < 8; ++i) {
                if ((state * 4294967297ULL) & 4294967424ULL)
                    state = (state << 1) ^ 37;
                else
                    state <<= 1;
            }
        }
    """)
    types = LoopTypes(config, {"state": lt.BasicType(name="char", is_signed=False)}.get,
                      ast.resolved_to_legacy, ast.resolved_to_legacy)
    with pytest.raises(Unsupported):
        feedback(types, unit.items[0].body.items[0])


def test_propagate_an_argument_without_changing_the_signature(config):
    unit = program("static int f(int x) { return x + 1; } int main(void) { return f(5); }")
    graph = passes.StaticCalls(config, (), (), None)
    graph.build_call_graph(unit)
    unit, count = graph.propagate_constants(unit)
    fn, main = unit.items
    assert count == 1
    assert int_value(fn.body.items[0].value.left) == 5
    assert len(function_params(fn)) == len(main.body.items[0].value.args) == 1
    assert graph.propagate_constants(unit)[1] == 0


@pytest.mark.parametrize("body", [
    "x += 2; return x;",
    "int *p = &x; return *p;",
    "{ int x = 4; return x; }",
    "return 17;",
])
def test_keep_modified_escaped_shadowed_and_unused_parameters(config, body):
    unit = program(f"static int f(int x) {{ {body} }} int main(void) {{ return f(5); }}")
    graph = passes.StaticCalls(config, (), (), None)
    graph.build_call_graph(unit)
    original = deepcopy(unit)
    assert graph.propagate_constants(unit) == (original, 0)


def test_resolved_members_in_cast(config):
    from uc_core.floatness import FloatInfo

    unit = program("long f(void) { return (long)&((struct { char c; float v; } *)0)->v; }")
    assert FloatInfo(unit).fields == {"v"}
    ASTOptimizer(3, type_config=config).optimize(unit)


def test_explicit_sign_in_integer_type(config):
    promote = integer_types.promote
    assert promote(config, "unsigned char", False) == ("int", False)
    assert promote(config, "unsigned short int", False) == ("int", config.short_size == config.int_size)
    assert promote(config, "signed short", True) == ("int", False)
    assert promote(config, "unsigned", False) == ("int", True)
    assert promote(config, "signed long long int", True) == ("long long", False)

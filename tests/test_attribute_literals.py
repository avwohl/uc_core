"""Attribute processing must preserve the contents of C literals."""

import pytest

from uc_core.frontend import parse, UnsupportedConstructError


def string_tokens(source, strict=False):
    unit = parse(source, "strings.c", strict_unsupported=strict)
    return [decl.declarators[0].init[0].value.text for decl in unit.items]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("literal", [
    '"[[]]"', '"[[], [[]], [[], []]]"', '"[[gnu::interrupt]]"',
    r'"quote: \"[[deprecated]]\""', '"__attribute__((packed))"',
    '"int v __attribute__((vector_size(16)))"', '"__based(foo) near data"',
    '"__interrupt __fastcall __far"', 'u8"[[example]]"',
])
def test_attributes_inside_strings_are_data(literal, strict):
    assert string_tokens(f"const char *s = {literal};", strict) == [literal]


def test_removed_attributes_do_not_shift_the_next_literal():
    source = r"""
    const char *a = "0";
    [[deprecated("interrupt ]]")]] const char *b = "1";
    const char *c __attribute__((deprecated(")"))) = "[[C]]";
    const char __based(__segname("_DATA")) *d = "2";
    """
    assert string_tokens(source, strict=True) == ['"0"', '"1"', '"[[C]]"', '"2"']


def test_literal_before_a_real_interrupt_marker_keeps_line_numbers():
    src = 'const char *s = "[[interrupt]]";\n\n[[interrupt]] void f(void);'
    with pytest.raises(UnsupportedConstructError) as exc:
        parse(src, "strings.c", strict_unsupported=True)
    assert exc.value.line == 3


def test_digit_separators_do_not_change_literal_boundaries():
    src = """int a = 1'000; char *s = "[[]]"; int b = 2'000; int c = '[[x]]';"""
    a, s, b, c = (d.declarators[0].init for d in parse(src, "digits.c").items)
    assert (a.value.text, b.value.text) == ("1'000", "2'000")
    assert s[0].value.text == '"[[]]"'
    assert c.value.text == "'[[x]]'"

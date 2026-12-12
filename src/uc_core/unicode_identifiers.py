"""C identifier spelling in preprocessing tokens and ASCII assembler labels."""

from functools import lru_cache
import re
import unicodedata


ASCII_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_QUOTED_OR_COMMENT = r"""(?://[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')"""
_NUMBER = r"\.?[0-9](?:(?:[eEpP][+-])|[A-Za-z0-9_.]|'[A-Za-z0-9_])*"
_UCN = re.compile(
    _QUOTED_OR_COMMENT + "|" + _NUMBER
    + r"|\\(?:u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|u\{([0-9a-fA-F]+)\})",
    re.DOTALL,
)
_PREFIX = "__ucn_"


class IdentifierError(ValueError):
    """Invalid spelling of a C identifier or universal character name."""


def _ranges(codepoints):
    start = previous = None
    pieces = []
    for point in codepoints:
        if previous is not None and previous + 1 != point:
            pieces.append(_range(start, previous))
            start = None
        if start is None:
            start = point
        previous = point
    if previous is not None:
        pieces.append(_range(start, previous))
    return "".join(pieces)


def _range(start, end):
    first = rf"\U{start:08x}"
    return first if start == end else first + "-" + rf"\U{end:08x}"


@lru_cache(maxsize=1)
def _xid_classes():
    # Python's identifier predicates use the Unicode XID properties. Keep C's
    # ASCII underscore and find the non-ASCII ranges lazily.
    start, continuation = [], []
    for point in range(128, 0x110000):
        char = chr(point)
        if char.isidentifier():
            start.append(point)
            continuation.append(point)
        elif ("A" + char).isidentifier():
            continuation.append(point)
    return ("[A-Za-z_" + _ranges(start) + "]",
            "[A-Za-z_0-9" + _ranges(continuation) + "]")


def identifier_pattern(text):
    if text.isascii():
        return ASCII_IDENTIFIER
    start, continuation = _xid_classes()
    return start + continuation + "*"


def continuation_pattern(text):
    return r"[A-Za-z_0-9]" if text.isascii() else _xid_classes()[1]


def expand_ucns(text):
    """Decode universal character names outside literals and comments."""
    if "\\u" not in text and "\\U" not in text:
        return text

    def replace(match):
        digits = next((part for part in match.groups() if part), None)
        if digits is None:
            return match[0]
        point = int(digits, 16)
        if point < 0xA0 or 0xD800 <= point <= 0xDFFF or point > 0x10FFFF:
            raise IdentifierError(f"invalid universal character name {match[0]}")
        return chr(point)

    return _UCN.sub(replace, text)


@lru_cache(maxsize=1)
def _frontend_tokens():
    return re.compile(
        _QUOTED_OR_COMMENT + "|" + _NUMBER
        + "|(?P<identifier>" + identifier_pattern("é") + ")|(?P<invalid>[^\x00-\x7f])",
        re.DOTALL,
    )


def mangle_source(text):
    """Give Unicode identifiers reproducible, assembler-safe spellings."""
    if text.isascii():
        return text

    def replace(match):
        if match.lastgroup is None or match[0].isascii():
            return match[0]
        if match.lastgroup == "invalid":
            raise IdentifierError(f"invalid identifier character {match[0]!r}")
        if not unicodedata.is_normalized("NFC", match[0]):
            raise IdentifierError(f"identifier {match[0]!r} is not in Unicode NFC")
        return _PREFIX + match[0].encode("utf-8").hex()

    return _frontend_tokens().sub(replace, text)

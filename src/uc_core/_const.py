"""Integer-literal value helpers for the declarator-shape AST.

The auto-AST's :class:`uc_core.ast.IntLiteral` carries a ``Token``
(``value`` field) whose ``text`` is the source representation
(``"42"`` / ``"0x10"`` / ``"010"`` / ``"42uLL"`` / etc.). Consumers
that need the integer value as a Python ``int`` go through
:func:`int_value`; constant-folding passes that mint new literals
go through :func:`make_int_lit` (which synthesises a fake Token).
"""

from __future__ import annotations

import re

from . import ast


def int_value(lit) -> int:
    """Parse an ``IntLiteral``'s source text into a Python ``int``."""
    if not isinstance(lit, ast.IntLiteral):
        raise TypeError(f"int_value: expected IntLiteral, got {type(lit).__name__}")
    text = lit.value.text
    # Strip C integer-literal suffix. b/B are only legal as the
    # tail of the C23 wb/WB bit-precise-int suffix; standalone
    # b/B is not a suffix (would eat the hex digit in 0x0b).
    n = len(text)
    while n > 0:
        c = text[n - 1]
        if c in "uUlL":
            n -= 1
        elif c in "bB" and n >= 2 and text[n - 2] in "wW":
            n -= 2
        elif c in "wW":
            n -= 1
        else:
            break
    text = text[:n]
    text = text.replace("'", "")  # C23 digit separator
    if text.startswith(("0x", "0X")):
        # `0x` with nothing after (malformed or macro-expansion residue):
        # treat as 0 rather than crashing.
        return int(text[2:], 16) if len(text) > 2 else 0
    if text.startswith(("0b", "0B")):
        return int(text[2:], 2) if len(text) > 2 else 0
    if text.startswith(("0o", "0O")):
        return int(text[2:], 8)
    if text.startswith("0") and len(text) > 1 and all(c in "01234567" for c in text[1:]):
        return int(text, 8)
    return int(text) if text else 0


def int_flags(lit) -> tuple[bool, bool, bool, bool]:
    """Return (is_long, is_long_long, is_unsigned, is_hex) for an IntLiteral."""
    if not isinstance(lit, ast.IntLiteral):
        return False, False, False, False
    text = lit.value.text
    is_long = False
    is_long_long = False
    is_unsigned = False
    is_hex = text.startswith(("0x", "0X")) or (
        text.startswith("0") and len(text) > 1 and text[1] not in "xXbB."
    )
    n = len(text)
    while n > 0:
        c = text[n - 1]
        if c in "uU":
            is_unsigned = True
            n -= 1
        elif c in "lL":
            if is_long:
                is_long_long = True
            else:
                is_long = True
            n -= 1
        elif c in "bB" and n >= 2 and text[n - 2] in "wW":
            n -= 2
        elif c in "wW":
            n -= 1
        else:
            break
    return is_long, is_long_long, is_unsigned, is_hex


def float_value(lit) -> float:
    """Parse a ``FloatLiteral``'s source text into a Python ``float``."""
    if not isinstance(lit, ast.FloatLiteral):
        raise TypeError(
            f"float_value: expected FloatLiteral, got {type(lit).__name__}"
        )
    text = lit.value.text
    # Strip suffix: f / F / l / L / i / I / j / J (and combinations like
    # `fi` for `float imaginary`). Also strip C23 decimal-float
    # suffixes: df / DF, dd / DD, dl / DL (_Decimal32 / _Decimal64 /
    # _Decimal128).
    n = len(text)
    while n > 0 and text[n - 1] in "fFlLiIjJdD":
        n -= 1
    text = text[:n]
    text = text.replace("'", "")  # C23 digit separator
    # Hex floats start with 0x / 0X and use 'p' for the exponent.
    if text.startswith(("0x", "0X")):
        return float.fromhex(text)
    return float(text)


def float_is_imaginary(lit) -> bool:
    """Return True if a FloatLiteral has an i/I/j/J imaginary suffix."""
    if not isinstance(lit, ast.FloatLiteral):
        return False
    text = lit.value.text
    return any(c in "iIjJ" for c in text)


def float_is_float(lit) -> bool:
    """Return True if a FloatLiteral has an f/F suffix (type float, vs default double)."""
    if not isinstance(lit, ast.FloatLiteral):
        return False
    text = lit.value.text
    return any(c in "fF" for c in text)


def float_is_long(lit) -> bool:
    """Return True if a FloatLiteral has an l/L suffix (type long double)."""
    if not isinstance(lit, ast.FloatLiteral):
        return False
    text = lit.value.text
    return any(c in "lL" for c in text)


_DELIMITED_ESCAPE = re.compile(r"\\(?:x\{([0-9a-fA-F]+)\}|o\{([0-7]+)\})")


def delimited_escape(body, start):
    """Return the value and end of a delimited hex or octal escape."""
    match = _DELIMITED_ESCAPE.match(body, start)
    if match is None:
        return None
    hex_digits, octal_digits = match.groups()
    return (int(hex_digits, 16) if hex_digits else int(octal_digits, 8), match.end())


def char_value(lit) -> int:
    """Decode a ``CharLiteral`` to its integer value.

    Handles the standard escape sequences (``\\n``, ``\\t``, ``\\xNN``,
    octal, ``\\u``/``\\U``) plus the encoding-prefix variants (``u'a'``,
    ``U'a'``, ``L'a'``, ``u8'a'``). Multi-character constants (``'ab'``)
    pack the bytes into a single int, MSB-first, matching gcc."""
    if not isinstance(lit, ast.CharLiteral):
        raise TypeError(
            f"char_value: expected CharLiteral, got {type(lit).__name__}"
        )
    text = lit.value.text
    # Strip encoding prefix and pick the value mask: a wide char keeps
    # the full code value (`L'\400'` == 256), only plain/u8 char
    # constants truncate escapes to a byte.
    cmask = 0xFF
    if text.startswith("u8"):
        text = text[2:]
    elif text.startswith("u"):
        text = text[1:]
        cmask = 0xFFFF          # char16_t
    elif text.startswith(("U", "L")):
        text = text[1:]
        cmask = 0xFFFFFFFF      # char32_t / wchar_t (int on this target)
    # Strip the surrounding single quotes.
    if text.startswith("'") and text.endswith("'"):
        body = text[1:-1]
    else:
        body = text
    # NB: `\0` is intentionally NOT a named escape — it is the 1-digit
    # case of the octal-escape rule below, so `\001`, `\033`, `\377`
    # decode as single octal escapes instead of `\0` + literal digits
    # (which made `'\001'` a 3-char constant 0x3031). Mirrors the
    # string-literal decoder in codegen_helpers.
    esc = {"n": 10, "t": 9, "r": 13, "\\": 92, "'": 39, '"': 34,
           "a": 7, "b": 8, "f": 12, "v": 11, "?": 63}
    out: list[int] = []
    i = 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in esc:
                out.append(esc[nxt])
                i += 2
                continue
            if nxt in "xo" and body[i + 2:i + 3] == "{":
                escape = delimited_escape(body, i)
                if escape is not None:
                    value, i = escape
                    out.append(value & cmask)
                    continue
            if nxt == "x":
                j = i + 2
                hex_digits = "0123456789abcdefABCDEF"
                while j < len(body) and body[j] in hex_digits:
                    j += 1
                out.append(int(body[i + 2:j], 16) & cmask)
                i = j
                continue
            if nxt in "01234567":
                j = i + 1
                while j < len(body) and j < i + 4 and body[j] in "01234567":
                    j += 1
                out.append(int(body[i + 1:j], 8) & cmask)
                i = j
                continue
            out.append(ord(nxt))
            i += 2
            continue
        out.append(ord(body[i]))
        i += 1
    if not out:
        return 0
    # A wide char constant holds one full code value — don't byte-pack
    # (`L'\400'` == 256, not 0).
    if cmask != 0xFF and len(out) == 1:
        return out[0] & cmask
    # Multi-character (narrow) constant: pack MSB-first.
    val = 0
    for b in out:
        val = (val << 8) | (b & 0xFF)
    return val


def make_int_lit(value: int, *, is_hex: bool = False,
                 unsigned: bool = False) -> "ast.IntLiteral":
    """Synthesise an ``IntLiteral`` for a folded constant.

    The synthetic Token has ``text = str(value)`` (or ``hex()`` when
    ``is_hex``) so future :func:`int_value` calls can decode it. When
    ``unsigned`` a ``u`` suffix is appended so :func:`int_flags`
    reports the constant as unsigned — required so a fold of unsigned
    operands (``2U + 1U``) keeps its unsigned type for the *next*
    fold (e.g. a relational comparison). The ``line`` / ``column`` /
    ``offset`` fields are zeroed.
    """
    text = hex(value) if is_hex else str(value)
    if unsigned:
        text += "u"
    tok = _make_token("INT_LIT", text)
    pos = ast._Pos()
    return ast.IntLiteral(value=tok, pos=pos)


def _make_token(name: str, text: str):
    """Build a synthetic uplox Token (lex-side type, re-exported via c23_parser)."""
    from .c23_parser import Token
    return Token(name=name, text=text, line=0, column=0, offset=0, file_id=0)

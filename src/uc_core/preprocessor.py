"""
C Preprocessor for uc80 compiler.

Implements full C preprocessor functionality:
- #include "file" and #include <file>
- #define for object-like and function-like macros
- #undef
- #ifdef, #ifndef, #if, #elif, #else, #endif
- #error, #warning, #pragma, #line
- Token pasting (##) and stringification (#)
- Predefined macros (__FILE__, __LINE__, __DATE__, __TIME__, etc.)
- Variadic macros (__VA_ARGS__)
"""

import bisect
import re
import os
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
from functools import lru_cache

from .unicode_identifiers import (
    ASCII_IDENTIFIER, continuation_pattern, expand_ucns, identifier_pattern,
)


_C_ATTRIBUTE_VERSIONS = {
    "deprecated": "201904", "fallthrough": "201910",
    "maybe_unused": "202106", "nodiscard": "202003",
    "noreturn": "202202", "_Noreturn": "202202",
    "reproducible": "202207", "unsequenced": "202207",
}


@dataclass
class Macro:
    """Represents a preprocessor macro."""
    name: str
    params: Optional[list[str]] = None  # None for object-like, list for function-like
    body: str = ""
    is_variadic: bool = False
    is_predefined: bool = False


@dataclass
class PreprocessorState:
    """State for conditional compilation."""
    condition_stack: list[bool] = field(default_factory=list)  # True if currently active
    seen_else: list[bool] = field(default_factory=list)  # Track if #else was seen
    # `any_taken[-1]` is True iff some `#if` / `#elif` branch in the
    # current chain has already evaluated true. Used by `#elif` and
    # `#else` to suppress later branches once a winning one fires.
    any_taken: list[bool] = field(default_factory=list)


class PreprocessorError(Exception):
    """Preprocessor error with location info."""
    def __init__(self, message: str, filename: str, line: int):
        self.message = message
        self.filename = filename
        self.line = line
        super().__init__(f"{filename}:{line}: {message}")


class _LazyArgs:
    """The macro-expanded arguments of one call, each made on first use."""

    def __init__(self, pp: "Preprocessor", args: list):
        self._pp = pp
        self._args = args
        self._done: dict = {}

    def __getitem__(self, n: int) -> str:
        n = range(len(self._args))[n]
        if n not in self._done:
            arg = self._args[n]
            pp = self._pp
            if arg and any(m_name in arg for m_name in pp.macros
                           if m_name not in pp.expanding):
                arg = pp._expand_macros(arg, strip_marks=True)
            self._done[n] = arg
        return self._done[n]


class Preprocessor:
    """Full C preprocessor implementation."""

    def __init__(self, include_paths: Optional[list[str]] = None,
                 target_predefines: Optional[dict[str, str]] = None):
        self.include_paths = include_paths or []
        self.target_predefines = target_predefines or {}
        self.macros: dict[str, Macro] = {}
        self.state = PreprocessorState()
        self.current_file = "<unknown>"
        self.current_line = 0
        self.included_files: set[str] = set()  # For include guard tracking
        self.expanding: set[str] = set()  # Prevent recursive macro expansion
        self.macro_stack: dict[str, list[Optional[Macro]]] = {}  # For push_macro/pop_macro
        self.printf_features: set[str] | None = None  # From #pragma printf
        self.scanf_features: set[str] | None = None   # From #pragma scanf
        # From #pragma uc80 <verb> <args>: (verb, [args], file, line) in
        # source order.  The preprocessor only records them; the compiler
        # driver decides what a verb means (keep, public, vector).
        self.target_pragmas: list[tuple[str, list[str], str, int]] = []
        # (file, line) of each line of the text that preprocess() returned,
        # so a host can name the real source line of a diagnostic.  The
        # output has no line markers: directives and continued lines
        # vanish, and an include is spliced in.
        self.line_map: list[tuple[str, int]] = []
        # A logical line that joined continued lines (backslash-newline) is
        # one output line, but its tokens come from several source lines:
        # output line index -> [(column, file, line), ...], the places
        # (0-based columns of the output line, ascending) where a later
        # source line begins.  A token at or after a column has that line.
        self.line_breaks: dict[int, list[tuple[int, str, int]]] = {}
        # Value of the next __COUNTER__ (a common extension: 0, 1, 2, ...,
        # one step at each use).
        self._counter = 0
        # When true, preprocess() keeps `#pragma` lines in its output and
        # turns each `_Pragma("x")` into a `#pragma x` line: the text of
        # a `-E` run.  Off for a compile; a pragma is then only recorded.
        self.keep_pragmas = False
        self.consume_pragma_operators = False
        self._included_map: Optional[list] = None
        self._included_breaks: Optional[dict] = None

        # Initialize predefined macros
        self._init_predefined_macros()

    def _init_predefined_macros(self) -> None:
        """Initialize standard predefined macros."""
        now = datetime.now()

        # Standard C macros
        self.macros["__STDC__"] = Macro("__STDC__", body="1", is_predefined=True)
        self.macros["__STDC_VERSION__"] = Macro("__STDC_VERSION__", body="202311L", is_predefined=True)
        # Conditional queries are evaluated by _evaluate_condition. The
        # self-reference also makes #ifdef and defined() recognize the operator.
        self.macros["__has_include"] = Macro(
            "__has_include", body="__has_include", is_predefined=True)
        self.macros["__has_c_attribute"] = Macro(
            "__has_c_attribute", body="__has_c_attribute", is_predefined=True)

        # GCC's ``__builtin_offsetof(type, member)`` is the underlying
        # form of the C ``offsetof`` macro from <stddef.h>. Some torture
        # tests use the builtin directly to size a sibling struct (e.g.
        # ``struct B { char a[sizeof(A) - __builtin_offsetof(A, a)]; };``).
        # Expand it the same way <stddef.h>'s offsetof does — sizeof
        # of the address arithmetic on a null pointer.
        self.macros["__builtin_offsetof"] = Macro(
            "__builtin_offsetof",
            params=["type", "member"],
            body="((__SIZE_TYPE__)&((type *)0)->member)",
            is_predefined=True,
        )

        # The body is a placeholder; the expander gives each use its number.
        self.macros["__COUNTER__"] = Macro("__COUNTER__", body="0", is_predefined=True)

        # Date and time (fixed at preprocessing time)
        date_str = now.strftime("%b %d %Y")
        time_str = now.strftime("%H:%M:%S")
        self.macros["__DATE__"] = Macro("__DATE__", body=f'"{date_str}"', is_predefined=True)
        self.macros["__TIME__"] = Macro("__TIME__", body=f'"{time_str}"', is_predefined=True)

        # Target-supplied compiler/target identification macros (e.g. __UC80__,
        # __Z80__, __CPM__ for the Z80 backend; __UC386__, __I386__, __MSDOS__
        # for the x86 backend). uc_core itself is target-neutral.
        for name, body in self.target_predefines.items():
            self.macros[name] = Macro(name, body=body, is_predefined=True)

        # __FLT_/__DBL_/__LDBL_ characterisation macros now come from
        # the backend's ``TypeConfig`` via ``target_predefines`` — they
        # depend on the configured ``double``/``long double`` sizes
        # (uc80's ``double`` is 4 bytes, not 8). ``__CHAR_BIT__`` /
        # ``__SCHAR_MAX__`` likewise live in ``TypeConfig``.

        # C23/C24 compliance
        self.macros["__STDC_HOSTED__"] = Macro("__STDC_HOSTED__", body="1", is_predefined=True)
        self.macros["__STDC_IEC_559__"] = Macro("__STDC_IEC_559__", body="1", is_predefined=True)
        self.macros["__STDC_IEC_559_COMPLEX__"] = Macro("__STDC_IEC_559_COMPLEX__", body="1", is_predefined=True)
        self.macros["__STDC_IEC_60559_COMPLEX__"] = Macro("__STDC_IEC_60559_COMPLEX__", body="1", is_predefined=True)
        self.macros["__STDC_NO_ATOMICS__"] = Macro("__STDC_NO_ATOMICS__", body="1", is_predefined=True)
        self.macros["__STDC_NO_VLA__"] = Macro("__STDC_NO_VLA__", body="1", is_predefined=True)

        # Useful for version strings - timestamp as integer YYYYMMDD
        date_int = now.strftime("%Y%m%d")
        self.macros["__DATE_INT__"] = Macro("__DATE_INT__", body=date_int, is_predefined=True)

        # Time as integer HHMMSS
        time_int = now.strftime("%H%M%S")
        self.macros["__TIME_INT__"] = Macro("__TIME_INT__", body=time_int, is_predefined=True)

    @staticmethod
    def _strip_comments(source: str, removed: "list | None" = None,
                        filename: str = "<input>") -> str:
        """Replace /* ... */ and // ... comments with whitespace.

        Block comments → space (preserving embedded newlines so line
        numbers stay correct). Line comments → empty (the trailing
        newline stays). String and character literals are skipped so
        comment-like sequences inside them survive.

        Done as a pre-pass so the line-by-line loop below doesn't lose
        block-comment state across line boundaries — the previous
        line-local skip in `_expand_macros` couldn't see a `/*` opened
        on a prior line, so macros named inside multi-line comments
        were incorrectly expanded.

        ``removed``, when given, receives the index of the output line
        that lost a physical line to a backslash-newline inside a block
        comment (the splice is gone, so the later lines count one less
        than the file does); ``_physical_line`` adds them back.  A line
        comment that ends in a backslash goes on in the next line (phase 2
        of translation joins the lines first): the newline stays, to keep
        the count of lines.
        """
        out = []
        i = 0
        n = len(source)
        while i < n:
            c = source[i]
            # String literal — copy through, respecting backslash escapes.
            if c == '"':
                out.append(c)
                i += 1
                while i < n:
                    out.append(source[i])
                    if source[i] == '\\' and i + 1 < n:
                        i += 1
                        out.append(source[i])
                    elif source[i] == '"':
                        i += 1
                        break
                    i += 1
                continue
            # Char literal — same treatment.
            if c == "'":
                out.append(c)
                i += 1
                while i < n:
                    out.append(source[i])
                    if source[i] == '\\' and i + 1 < n:
                        i += 1
                        out.append(source[i])
                    elif source[i] == "'":
                        i += 1
                        break
                    i += 1
                continue
            # Block comment.
            if c == '/' and i + 1 < n and source[i + 1] == '*':
                j = source.find('*/', i + 2)
                if j < 0:
                    raise PreprocessorError("unterminated block comment",
                                            filename, source.count('\n', 0, i) + 1)
                # Replace with a single space, but keep any newlines
                # that were in the comment so line numbering matches.
                # Exception: `\\\n` is line-spliced away by phase 2
                # of the C standard BEFORE phase 3 (comment removal)
                # sees it — so don't preserve the newline that came
                # from a `\` continuation. Multi-line macro bodies
                # whose comment text wraps with `\` (lwIP's pbuf.h's
                # `PBUF_CHECK_FREE_OOSEQ` is the trip wire) need this:
                # otherwise the newlines they shouldn't have contributed
                # split the macro body and the trailing brace fragments
                # leak out as bogus file-scope code.
                k = i
                end = j + 2
                while k < end:
                    if (source[k] == '\\' and k + 1 < end
                            and source[k + 1] == '\n'):
                        k += 2  # phase 2 ate the splice; no newline
                        if removed is not None:
                            removed.append(
                                sum(x.count('\n') for x in out))
                    elif source[k] == '\n':
                        out.append('\n')
                        k += 1
                    else:
                        k += 1
                out.append(' ')
                i = j + 2
                continue
            # Line comment — replace through end of line with empty
            # text; the `\n` itself stays.
            if c == '/' and i + 1 < n and source[i + 1] == '/':
                j = source.find('\n', i + 2)
                # a backslash before the newline joins the next line
                while j > 0 and source[j - 1] == '\\':
                    out.append('\n')
                    j = source.find('\n', j + 1)
                if j < 0:
                    return ''.join(out)
                i = j  # leave the \n in place
                continue
            out.append(c)
            i += 1
        return ''.join(out)

    def preprocess(self, source: str, filename: str = "<stdin>") -> str:
        """Preprocess source code and return the result."""
        self.current_file = filename
        self.current_line = 0

        # Set __FILE__ for this file
        self.macros["__FILE__"] = Macro("__FILE__", body=f'"{filename}"', is_predefined=True)

        # Strip UTF-8 BOM if present. Many editors save C++ headers
        # with a leading BOM (`\xef\xbb\xbf`); real compilers accept
        # it silently per the implementation-defined behavior in
        # [lex.charset]. Without this our scanner trips on the BOM
        # bytes when the file is included transitively.
        if source.startswith("﻿"):
            source = source[1:]

        # Strip comments up front so multi-line /* */ blocks don't
        # leak macro-expansion into their interior on subsequent lines.
        removed: list = []
        source = self._strip_comments(source, removed, filename)
        phys = lambda idx: idx + 1 + bisect.bisect_left(removed, idx)  # noqa: E731

        lines = source.split('\n')
        output_lines = []
        out_map = []   # (file, line) of each output line; see line_map
        out_breaks: dict = {}   # see line_breaks

        # Track line offset for #line directive support
        # virtual_line = actual_line + line_offset
        line_offset = 0

        i = 0
        while i < len(lines):
            self.current_line = phys(i) + line_offset
            # Update __LINE__
            self.macros["__LINE__"] = Macro("__LINE__", body=str(self.current_line), is_predefined=True)

            line = lines[i]
            actual_line = phys(i)  # Actual line before continuation
            starts = [(0, actual_line)]   # (offset in line, source line)

            # Handle line continuation
            while line.endswith('\\') and i + 1 < len(lines):
                line = line[:-1] + lines[i + 1]
                starts.append((len(line) - len(lines[i + 1]), phys(i + 1)))
                i += 1
            try:
                line = expand_ucns(line)
            except ValueError as error:
                raise PreprocessorError(str(error), self.current_file, self.current_line) from error

            # Save current_line before processing directive (it may change via #line)
            old_line = self.current_line
            file_now = self.current_file

            # Check if this is a preprocessor directive
            stripped = line.lstrip()
            if stripped.startswith('#'):
                self._included_map = None
                result = self._process_directive(stripped[1:].strip())
                if result is not None:
                    output_lines.append(result)
                    self._note_lines(out_map, result, file_now, actual_line,
                                     out_breaks, line_offset=line_offset)
                # Check if #line changed current_line
                if self.current_line != old_line:
                    # Update line_offset so future lines use the new numbering
                    line_offset = self.current_line - actual_line
            elif self._is_active():
                # Regular line - expand macros
                # Join subsequent lines if a function-like macro invocation
                # has unclosed parentheses spanning multiple lines
                while (i + 1 < len(lines)
                       and self._has_unclosed_macro_call(
                           line, self._next_code_line(lines, i))):
                    i += 1
                    line = line + '\n' + lines[i]
                    starts.append((len(line) - len(lines[i]), phys(i)))
                expanded = self._expand_line(line)
                output_lines.append(expanded)
                self._included_map = None
                self._note_lines(out_map, expanded, self.current_file,
                                 actual_line, out_breaks,
                                 line_offset=line_offset, starts=starts,
                                 source_text=line)
            # else: skip line (inactive conditional block)

            i += 1

        # Check for unclosed conditionals
        if self.state.condition_stack:
            raise PreprocessorError("Unterminated #if/#ifdef/#ifndef",
                                   self.current_file, self.current_line)

        self.line_map = out_map
        self.line_breaks = out_breaks
        return '\n'.join(output_lines)

    @staticmethod
    def _remap_offsets(old: str, new: str, offsets: list) -> list:
        """Offsets in ``old`` as offsets in ``new`` (the macro expansion of
        ``old``): the text that both share at the start and at the end keeps
        its place; an offset inside the part that changed goes to the start
        of the change."""
        if old == new:
            return list(offsets)
        n = min(len(old), len(new))
        pre = 0
        while pre < n and old[pre] == new[pre]:
            pre += 1
        suf = 0
        while (suf < n - pre
               and old[len(old) - 1 - suf] == new[len(new) - 1 - suf]):
            suf += 1
        out = []
        for off in offsets:
            if off <= pre:
                out.append(off)
            elif off >= len(old) - suf:
                out.append(off + len(new) - len(old))
            else:
                out.append(pre)
        return out

    def _note_lines(self, out_map: list, text: str, filename: str,
                    line: int, out_breaks: "dict | None" = None, *,
                    line_offset: int = 0, starts: "list | None" = None,
                    source_text: "str | None" = None) -> None:
        """Record the origin of each output line of one output item.
        An included file gives its own map (``_included_map``); any other
        item starts at ``line`` of ``filename`` and goes on from there.
        ``starts`` are the (offset in ``source_text``, source line) of each
        source line that the item joined (continued lines, and the lines of
        a macro call); a source line that begins inside an output line is
        recorded in ``out_breaks``.  ``line_offset`` is the shift that a
        ``#line`` directive made."""
        inc = self._included_map
        inc_breaks = self._included_breaks or {}
        self._included_map = None
        self._included_breaks = None
        nlines = text.count('\n') + 1
        if inc is not None and len(inc) == nlines:
            base = len(out_map)
            out_map.extend(inc)
            if out_breaks is not None:
                for k, v in inc_breaks.items():
                    out_breaks[base + k] = list(v)
            return
        base = len(out_map)
        if not starts or len(starts) == 1 or source_text is None:
            out_map.extend((filename, line + line_offset + k)
                           for k in range(nlines))
            return
        offs = self._remap_offsets(source_text, text,
                                   [o for o, _l in starts])
        line_at = [0]                        # offset of each output line
        for idx, ch in enumerate(text):
            if ch == '\n':
                line_at.append(idx + 1)
        first = {}                           # output line -> source line
        for (off, src), new_off in zip(starts, offs):
            k = 0
            while k + 1 < len(line_at) and line_at[k + 1] <= new_off:
                k += 1
            col = new_off - line_at[k]
            if col == 0:
                first[k] = src
            elif out_breaks is not None:
                out_breaks.setdefault(base + k, []).append(
                    (col, filename, src + line_offset))
        cur = line
        for k in range(nlines):
            cur = first.get(k, cur + (1 if k else 0))
            out_map.append((filename, cur + line_offset))
        if out_breaks is not None:
            for k in range(nlines):
                if base + k in out_breaks:
                    out_breaks[base + k].sort()

    _PRAGMA_OP = re.compile(
        r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')"""
        r"""|\b_Pragma\s*\(\s*(?:u8|u|U|L)?"((?:\\.|[^"\\\n])*)"\s*\)""")

    def _expand_line(self, line: str) -> str:
        """Expand the macros of one logical line.  With `keep_pragmas`
        each `_Pragma("x")` operator becomes a `#pragma x` line (C23
        6.10.10: the string is un-escaped: `\\"` to `"`, `\\\\` to `\\`)."""
        expanded = self._expand_macros(line)
        if (not self.keep_pragmas and not self.consume_pragma_operators
                or '_Pragma' not in expanded):
            return expanded

        def op(m):
            if m.group(2) is None:
                return m.group(0)
            text = re.sub(r'\\(["\\])', r'\1', m.group(2))
            if self.consume_pragma_operators:
                self._process_pragma(text)
            if not self.keep_pragmas:
                return re.sub(r'[^\n]', ' ', m.group(0))
            if re.match(r'(once\b|(push|pop)_macro\b)', text.strip()):
                return ''       # the host consumes these
            return '\n#pragma ' + text + '\n'
        return self._PRAGMA_OP.sub(op, expanded)

    def _calls_function_macro(self, name: str) -> bool:
        """True if `name` is a function-like macro, or an object-like macro
        whose replacement list ends with the name of one (`#define obj f`:
        `obj` and a `(` on the next line make a call of f)."""
        for _ in range(16):
            mac = self.macros.get(name)
            if mac is None:
                return False
            if mac.params is not None:
                return True
            toks = [t for t in self._pp_tokens(mac.body) if t[0] != 'ws']
            if not toks or toks[-1][0] != 'id' or toks[-1][1] == name:
                return False
            name = toks[-1][1]
        return False

    @staticmethod
    def _next_code_line(lines: list, i: int) -> "str | None":
        """The first line after lines[i] that is not blank (comments are
        already gone).  A function-like macro name at the end of a line
        takes its `(` from there, over blank and comment-only lines."""
        for k in range(i + 1, len(lines)):
            if lines[k].strip():
                return lines[k]
        return None

    def _has_unclosed_macro_call(self, text: str,
                                 next_line: "str | None" = None) -> bool:
        """Check if text contains a function-like macro name followed by unclosed parens.

        [cpp.replace] puts NO line constraint between a function-like macro's
        NAME and its `(` -- only whitespace, and a newline IS whitespace. Boost
        relies on that:

            BOOST_STATIC_CONSTANT
              (bool,
               value = ((sizeof(F) <= sizeof(function_buffer) && ...)));

        The paren scan below only skipped ' ' and '\t', and this predicate is
        called per LINE, so a macro name ending a line looked "closed", the
        caller never merged the next line, and the invocation survived
        UNEXPANDED. In boost that silently deleted the `value` member of
        function_allows_small_object_optimization, which then read TRUE as a
        template argument and FALSE in an `if` -- boost::function stored its
        functor inline and read it back as an obj_ptr, and Boost.Test crashed
        calling through the result.

        `next_line` (when supplied) is consulted ONLY for that end-of-line case,
        and only to confirm the continuation REALLY opens with `(`. Without that
        check a bare macro name at end of line -- legal, and NOT an invocation --
        would make the caller swallow the following line, `#directive` included.

        Skips over string / char literals AND `//` line and `/* */` block
        comments — apostrophes inside a comment ("viewer's") would otherwise
        spoof the string tracker and make the merge loop gobble the rest of
        the file looking for a matching paren.
        """
        import re
        for m in re.finditer(identifier_pattern(text), text):
            name = m.group()
            if self._calls_function_macro(name):
                # Found a function-like macro - check if parens are unclosed
                pos = m.end()
                # Skip whitespace. NEWLINES COUNT: once the caller has merged a
                # continuation line, `text` holds "NAME\n   (args..." and the
                # name is followed by '\n', not a space. Accepting only ' \t'
                # made this predicate report "closed" on the very first merged
                # line, so the merge loop stopped after ONE line and the
                # invocation stayed unexpanded anyway.
                while pos < len(text) and text[pos] in ' \t\n\r':
                    pos += 1
                if pos >= len(text) and next_line is not None:
                    # Name ends the line: an invocation only if the NEXT line
                    # opens with '(' (comments/blank prefix stripped).
                    if next_line.lstrip().startswith('('):
                        return True
                if pos < len(text) and text[pos] == '(':
                    # Count parens from here
                    depth = 0
                    in_string = False
                    quote_char = None
                    j = pos
                    while j < len(text):
                        ch = text[j]
                        if in_string:
                            if ch == '\\' and j + 1 < len(text):
                                j += 2
                                continue
                            if ch == quote_char:
                                in_string = False
                        elif ch in '"\'':
                            in_string = True
                            quote_char = ch
                        elif ch == '/' and j + 1 < len(text) and text[j + 1] == '/':
                            # Line comment — skip to end of line.
                            nl = text.find('\n', j + 2)
                            j = len(text) if nl == -1 else nl
                            continue
                        elif ch == '/' and j + 1 < len(text) and text[j + 1] == '*':
                            # Block comment — skip to closing */.
                            end = text.find('*/', j + 2)
                            j = len(text) if end == -1 else end + 2
                            continue
                        elif ch == '(':
                            depth += 1
                        elif ch == ')':
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    if depth > 0:
                        return True
                    # The call is closed and ends the line.  Its result
                    # may end with a function-like macro name (`ID(f)`),
                    # which takes a `(` from the next code line.
                    if (next_line is not None and j < len(text)
                            and not text[j + 1:].strip()
                            and next_line.lstrip().startswith('(')):
                        return True
        return False

    def _preprocess_included(self, source: str, filename: str, parent_stack_depth: int) -> str:
        """Preprocess an included file, checking only for conditionals opened in this file."""
        self.current_file = filename
        self.current_line = 0

        # Set __FILE__ for this file
        self.macros["__FILE__"] = Macro("__FILE__", body=f'"{filename}"', is_predefined=True)

        # Strip comments up front (see preprocess() — same reason).
        removed: list = []
        source = self._strip_comments(source, removed, filename)
        phys = lambda idx: idx + 1 + bisect.bisect_left(removed, idx)  # noqa: E731

        lines = source.split('\n')
        output_lines = []
        out_map = []
        out_breaks: dict = {}
        line_offset = 0             # the shift that a #line made

        i = 0
        while i < len(lines):
            self.current_line = phys(i) + line_offset
            actual_line = phys(i)
            self.macros["__LINE__"] = Macro("__LINE__", body=str(self.current_line), is_predefined=True)

            line = lines[i]
            starts = [(0, actual_line)]

            # Handle line continuation
            while line.endswith('\\') and i + 1 < len(lines):
                line = line[:-1] + lines[i + 1]
                starts.append((len(line) - len(lines[i + 1]), phys(i + 1)))
                i += 1

            old_line = self.current_line
            file_now = self.current_file
            try:
                line = expand_ucns(line)
            except ValueError as error:
                raise PreprocessorError(str(error), file_now, old_line) from error

            # Check if this is a preprocessor directive
            stripped = line.lstrip()
            if stripped.startswith('#'):
                self._included_map = None
                result = self._process_directive(stripped[1:].strip())
                if result is not None:
                    output_lines.append(result)
                    self._note_lines(out_map, result, file_now, actual_line,
                                     out_breaks, line_offset=line_offset)
                if self.current_line != old_line:
                    line_offset = self.current_line - actual_line
            elif self._is_active():
                # Function-like macro invocations whose `( ... )` spans
                # several lines (chocolate-doom's `PACKED_STRUCT(...)`,
                # for example) only expand correctly if we glue the
                # follow-on lines onto the head before _expand_macros
                # runs. The top-level preprocess() loop does this; the
                # included-file path was missing the same merge.
                while (i + 1 < len(lines)
                       and self._has_unclosed_macro_call(
                           line, self._next_code_line(lines, i))):
                    i += 1
                    line = line + '\n' + lines[i]
                    starts.append((len(line) - len(lines[i]), phys(i)))
                expanded = self._expand_line(line)
                output_lines.append(expanded)
                self._included_map = None
                self._note_lines(out_map, expanded, self.current_file,
                                 actual_line, out_breaks,
                                 line_offset=line_offset, starts=starts,
                                 source_text=line)

            i += 1

        # Check for unclosed conditionals opened in THIS file only
        if len(self.state.condition_stack) > parent_stack_depth:
            raise PreprocessorError("Unterminated #if/#ifdef/#ifndef",
                                   self.current_file, self.current_line)

        self._included_map = out_map
        self._included_breaks = out_breaks
        return '\n'.join(output_lines)

    def preprocess_file(self, filepath: str) -> str:
        """Preprocess a file."""
        filepath = os.path.abspath(filepath)
        try:
            with open(filepath, 'r') as f:
                source = f.read()
        except UnicodeDecodeError:
            with open(filepath, 'r', encoding='latin-1') as f:
                source = f.read()

        # Add file's directory to include paths
        file_dir = os.path.dirname(filepath)
        if file_dir and file_dir not in self.include_paths:
            self.include_paths.insert(0, file_dir)

        return self.preprocess(source, filepath)

    def _is_active(self) -> bool:
        """Check if current code should be processed (not in inactive conditional)."""
        return all(self.state.condition_stack) if self.state.condition_stack else True

    def _process_directive(self, directive: str) -> Optional[str]:
        """Process a preprocessor directive. Returns output or None."""
        if not directive:
            return None  # Null directive

        # Parse directive name
        match = re.match(r'(\w+)\s*(.*)', directive)
        if not match:
            return None

        name = match.group(1)
        args = match.group(2)

        # Conditional directives are always processed (to track nesting)
        if name in ('if', 'ifdef', 'ifndef', 'elif', 'elifdef', 'elifndef',
                    'else', 'endif'):
            return self._process_conditional(name, args)

        # Other directives only processed if active
        if not self._is_active():
            return None

        if name == 'include':
            return self._process_include(args)
        elif name == 'embed':
            return self._process_embed(args)
        elif name == 'include_next':
            # GCC/Clang extension: start the include search AFTER the
            # directory containing the file that issued the directive.
            # Used by libc++ wrappers (e.g. its own `stddef.h` does
            # `#include_next <stddef.h>` to chain to the system one).
            return self._process_include(args, skip_current_dir=True)
        elif name == 'define':
            return self._process_define(args)
        elif name == 'undef':
            return self._process_undef(args)
        elif name == 'error':
            raise PreprocessorError(f"#error {args}", self.current_file, self.current_line)
        elif name == 'warning':
            import sys
            print(f"{self.current_file}:{self.current_line}: warning: {args}", file=sys.stderr)
            return None
        elif name == 'pragma':
            self._process_pragma(args)
            # -E output: a host `cc -E` keeps the line.  The compiler
            # needs no such line, so the text stays as it was unless the
            # host asks (`keep_pragmas`).
            # (clang consumes `once`, `push_macro` and `pop_macro`.)
            if (self.keep_pragmas and not re.match(
                    r'(once\b|(push|pop)_macro\b)', args.strip())):
                return '#pragma ' + args.strip()
            return None
        elif name == 'line':
            # Expand macros in #line args (e.g., #line MACRO -> #line value)
            expanded_args = self._expand_macros(args)
            return self._process_line(expanded_args)
        else:
            raise PreprocessorError(f"Unknown directive: #{name}",
                                   self.current_file, self.current_line)

    def _process_include(self, args: str, skip_current_dir: bool = False) -> str:
        """Process #include directive. `skip_current_dir=True` implements
        the `#include_next` semantic: start searching AFTER the
        directory that contained the file issuing the directive."""
        args = args.strip()

        # Determine include type and filename
        if args.startswith('"'):
            # Find closing quote - handle trailing comments
            end = args.find('"', 1)
            if end == -1:
                raise PreprocessorError(f"Invalid #include syntax: {args}",
                                       self.current_file, self.current_line)
            filename = args[1:end]
            search_paths = [os.path.dirname(self.current_file)] + self.include_paths
        elif args.startswith('<'):
            # Find closing angle bracket - handle trailing comments
            end = args.find('>')
            if end == -1:
                raise PreprocessorError(f"Invalid #include syntax: {args}",
                                       self.current_file, self.current_line)
            filename = args[1:end]
            search_paths = self.include_paths
        else:
            raise PreprocessorError(f"Invalid #include syntax: {args}",
                                   self.current_file, self.current_line)

        # `#include_next`: drop search paths up to and including the
        # directory holding the current file. Lets libc++'s own
        # `stddef.h` chain through to the system's `stddef.h`.
        if skip_current_dir:
            current_dir = (
                os.path.abspath(os.path.dirname(self.current_file))
                if self.current_file else None
            )
            if current_dir is not None:
                pruned = []
                seen_current = False
                for p in search_paths:
                    if (not seen_current
                            and os.path.abspath(p) == current_dir):
                        seen_current = True
                        continue
                    if seen_current:
                        pruned.append(p)
                search_paths = pruned

        # Resolve against the search paths (exact match, then a
        # case-insensitive scan for DOS-era sources; backslash-
        # normalized). Shared with `__has_include` so both agree.
        full_path = self._search_for_include(filename, search_paths)
        if full_path is not None:
            # Save current state
            saved_file = self.current_file
            saved_line = self.current_line
            saved_stack_depth = len(self.state.condition_stack)

            # Preprocess included file. Period code sometimes embeds
            # non-UTF-8 bytes (`\xCD` etc.); surrogateescape lets the
            # preprocessor see them as opaque high-bit characters
            # that flow through to the lexer (which already handles
            # them via main.py's surrogateescape read).
            with open(full_path, 'r', errors='surrogateescape') as f:
                content = f.read()

            # Strip UTF-8 BOM if present (some EASTL/EABase
            # headers start with one). See preprocess() for the
            # rationale.
            if content.startswith("﻿"):
                content = content[1:]

            result = self._preprocess_included(content, full_path, saved_stack_depth)

            # Restore state
            self.current_file = saved_file
            self.current_line = saved_line
            self.macros["__FILE__"] = Macro("__FILE__", body=f'"{saved_file}"', is_predefined=True)

            return result

        raise PreprocessorError(f"Cannot find include file: {filename}",
                               self.current_file, self.current_line)

    def _search_for_include(self, filename: str,
                            search_paths: list[str]) -> Optional[str]:
        """Resolve a header name against ``search_paths``.

        Returns the absolute path of the first match — exact first,
        then a case-insensitive scan so DOS-era sources that mix case
        (`#include "global.h"` next to a real `GLOBAL.H`) work on
        case-sensitive hosts — or ``None`` if not found. Windows-style
        backslashes in the name are normalized to forward slashes.
        """
        if "\\" in filename:
            filename = filename.replace("\\", "/")
        for path in search_paths:
            candidate = os.path.join(path, filename) if path else filename
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
        target_lower = filename.lower()
        for path in search_paths:
            base = path or "."
            try:
                entries = os.listdir(base)
            except OSError:
                continue
            for entry in entries:
                if entry.lower() == target_lower:
                    return os.path.abspath(os.path.join(path, entry))
        return None

    def _process_embed(self, args: str) -> str:
        """Replace a C23 resource directive with its comma-separated bytes."""
        header = r'\s*(?:"([^"]+)"|<([^>]+)>)'
        match = re.match(header, args)
        if match is None:
            args = self._expand_macros(args)
            match = re.match(header, args)
        if match is None:
            raise PreprocessorError("Expected a resource name after #embed",
                                    self.current_file, self.current_line)
        quoted, angled = match.groups()
        search_paths = self.include_paths
        if quoted is not None:
            search_paths = [os.path.dirname(self.current_file), *search_paths]

        parameters = {}
        tail = self._expand_macros(args[match.end():]).strip()
        while tail:
            param = re.match(r'[A-Za-z_]\w*', tail)
            if param is None:
                raise PreprocessorError("Expected an #embed parameter",
                                        self.current_file, self.current_line)
            name = param.group(0)
            if name.startswith('__') and name.endswith('__'):
                name = name[2:-2]
            if name not in ('limit', 'prefix', 'suffix', 'if_empty'):
                raise PreprocessorError(f"Unknown #embed parameter: {name}",
                                        self.current_file, self.current_line)
            if name in parameters:
                raise PreprocessorError(f"Duplicate #embed parameter: {name}",
                                        self.current_file, self.current_line)
            parsed = self._parse_macro_args(tail, param.end())
            if parsed is None:
                raise PreprocessorError(f"Expected parentheses after #embed {name}",
                                        self.current_file, self.current_line)
            _, end = parsed
            parameters[name] = ','.join(self._raw_args)
            tail = tail[end:].strip()

        limit = None
        if 'limit' in parameters:
            limit = self._evaluate_pp_expression(parameters['limit'])
            if not isinstance(limit, int) or limit < 0:
                raise PreprocessorError("#embed limit requires a nonnegative integer",
                                        self.current_file, self.current_line)

        filename = quoted or angled
        path = self._search_for_include(filename, search_paths)
        if path is None:
            raise PreprocessorError(f"Cannot find embed resource: {filename}",
                                    self.current_file, self.current_line)
        try:
            with open(path, 'rb') as resource:
                data = resource.read() if limit is None else resource.read(limit)
        except (OSError, OverflowError) as exc:
            raise PreprocessorError(f"Cannot read embed resource {filename}: {exc}",
                                    self.current_file, self.current_line) from exc
        if not data:
            return parameters.get('if_empty', '')
        return ' '.join((parameters.get('prefix', ''), ','.join(map(str, data)),
                         parameters.get('suffix', '')))

    def _has_include_file(self, args: str, *,
                          skip_current_dir: bool = False) -> bool:
        """Back the `__has_include(<h>)` / `__has_include("h")` operator
        (and the `__has_include_next` GCC/Clang extension).

        Resolves the header name exactly like `#include` would —
        angle-bracket names search only the include-path list,
        quoted names also search the current file's directory — and
        returns whether the file exists. `skip_current_dir=True`
        implements `__has_include_next` (start after the directory of
        the file issuing the query)."""
        args = args.strip()
        if args.startswith('<'):
            end = args.find('>')
            if end == -1:
                return False
            filename = args[1:end]
            search_paths = list(self.include_paths)
        elif args.startswith('"'):
            end = args.find('"', 1)
            if end == -1:
                return False
            filename = args[1:end]
            search_paths = [os.path.dirname(self.current_file)] + self.include_paths
        else:
            return False
        if skip_current_dir:
            current_dir = (
                os.path.abspath(os.path.dirname(self.current_file))
                if self.current_file else None
            )
            if current_dir is not None:
                pruned = []
                seen_current = False
                for p in search_paths:
                    if (not seen_current
                            and os.path.abspath(p) == current_dir):
                        seen_current = True
                        continue
                    if seen_current:
                        pruned.append(p)
                search_paths = pruned
        return self._search_for_include(filename, search_paths) is not None

    def _expand_has_include(self, expr: str) -> str:
        """Replace `__has_include(...)` / `__has_include_next(...)` in a
        `#if`/`#elif` expression with `1` or `0` based on whether the
        named header resolves. Scan before macro expansion to protect
        literal header names, and again afterwards for macro operands."""
        # `__has_include_next` first (the longer name) so the
        # `__has_include` pattern doesn't match its prefix.
        expr = re.sub(
            r'\b__has_include_next\s*\(\s*(<[^>]*>|"[^"]*")\s*\)',
            lambda m: '1' if self._has_include_file(
                m.group(1), skip_current_dir=True) else '0',
            expr,
        )
        expr = re.sub(
            r'\b__has_include\s*\(\s*(<[^>]*>|"[^"]*")\s*\)',
            lambda m: '1' if self._has_include_file(m.group(1)) else '0',
            expr,
        )
        return expr

    @staticmethod
    def _strip_directive_comments(text: str) -> str:
        """Trim `//` line and `/* */` block comments from a directive arg.

        Walk the text, skipping characters inside string and char literals
        so a `//` or `/*` inside a quoted body stays intact. At directive
        scope a `//` always runs to end-of-line (the directive itself is
        already a single logical line by the time we see it)."""
        out = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in '"\'':
                quote = ch
                out.append(ch)
                i += 1
                while i < n:
                    out.append(text[i])
                    if text[i] == '\\' and i + 1 < n:
                        i += 1
                        out.append(text[i])
                    elif text[i] == quote:
                        i += 1
                        break
                    i += 1
                continue
            if ch == '/' and i + 1 < n:
                if text[i + 1] == '/':
                    return ''.join(out).rstrip()
                if text[i + 1] == '*':
                    end = text.find('*/', i + 2)
                    i = n if end < 0 else end + 2
                    out.append(' ')
                    continue
            out.append(ch)
            i += 1
        return ''.join(out).rstrip()

    def _process_define(self, args: str) -> None:
        """Process #define directive."""
        args = args.strip()
        # Strip trailing `// line-comment` and `/* block-comment */` from
        # the directive's text — period code happily tags `#define X 16
        # // 4 players` and the comment text would otherwise become
        # part of the macro body and leak into every expansion site.
        args = self._strip_directive_comments(args)
        if not args:
            raise PreprocessorError("Expected macro name after #define",
                                   self.current_file, self.current_line)

        # Check for function-like macro: NAME(params)
        # Note: In C, the ( must immediately follow the name with NO whitespace
        # for it to be a function-like macro. #define FOO (x) is object-like with value "(x)"
        ident = identifier_pattern(args)
        match = re.match(rf'({ident})\(\s*([^)]*)\s*\)\s*(.*)', args)
        if match:
            name = match.group(1)
            params_str = match.group(2).strip()
            body = match.group(3).strip()

            # Parse parameters
            is_variadic = False
            if params_str:
                params = [p.strip() for p in params_str.split(',')]
                # Check for variadic
                if params and params[-1] == '...':
                    params[-1] = '__VA_ARGS__'
                    is_variadic = True
                elif params and params[-1].endswith('...'):
                    # Named variadic: name...
                    params[-1] = params[-1][:-3].strip()
                    is_variadic = True
            else:
                params = []

            self.macros[name] = Macro(name, params=params, body=body, is_variadic=is_variadic)
        else:
            # Object-like macro: NAME or NAME value
            match = re.match(rf'({ident})\s*(.*)', args)
            if match:
                name = match.group(1)
                body = match.group(2).strip()
                self.macros[name] = Macro(name, body=body)
            else:
                raise PreprocessorError(f"Invalid #define syntax: {args}",
                                       self.current_file, self.current_line)

        return None

    def _process_undef(self, args: str) -> None:
        """Process #undef directive."""
        name = args.strip()
        if not re.fullmatch(identifier_pattern(name), name):
            raise PreprocessorError(f"Invalid macro name: {name}",
                                   self.current_file, self.current_line)
        if name in self.macros and (not self.macros[name].is_predefined
                                    or name == '__COUNTER__'):
            del self.macros[name]
        return None

    def _process_conditional(self, directive: str, args: str) -> None:
        """Process conditional compilation directives."""
        if directive == 'ifdef':
            name = args.strip()
            if self._is_active():
                result = name in self.macros
                self.state.condition_stack.append(result)
            else:
                self.state.condition_stack.append(False)
            self.state.seen_else.append(False)
            self.state.any_taken.append(self.state.condition_stack[-1])

        elif directive == 'ifndef':
            name = args.strip()
            if self._is_active():
                result = name not in self.macros
                self.state.condition_stack.append(result)
            else:
                self.state.condition_stack.append(False)
            self.state.seen_else.append(False)
            self.state.any_taken.append(self.state.condition_stack[-1])

        elif directive == 'if':
            if self._is_active():
                result = self._evaluate_condition(args)
                self.state.condition_stack.append(result)
            else:
                self.state.condition_stack.append(False)
            self.state.seen_else.append(False)
            self.state.any_taken.append(self.state.condition_stack[-1])

        elif directive in ('elif', 'elifdef', 'elifndef'):
            if not self.state.condition_stack:
                raise PreprocessorError(f"#{directive} without #if",
                                       self.current_file, self.current_line)
            if self.state.seen_else[-1]:
                raise PreprocessorError(f"#{directive} after #else",
                                       self.current_file, self.current_line)

            self.state.condition_stack.pop()
            already = self.state.any_taken[-1]
            outer_active = (
                len(self.state.condition_stack) == 0
                or all(self.state.condition_stack)
            )
            if not already and outer_active:
                if directive == 'elif':
                    result = self._evaluate_condition(args)
                else:
                    name = args.strip()
                    if not re.fullmatch(r'[A-Za-z_]\w*', name):
                        raise PreprocessorError(f"#{directive} requires an identifier",
                                                self.current_file, self.current_line)
                    result = (name in self.macros) == (directive == 'elifdef')
                self.state.condition_stack.append(result)
                if result:
                    self.state.any_taken[-1] = True
            else:
                self.state.condition_stack.append(False)

        elif directive == 'else':
            if not self.state.condition_stack:
                raise PreprocessorError("#else without #if",
                                       self.current_file, self.current_line)
            if self.state.seen_else[-1]:
                raise PreprocessorError("Multiple #else in conditional",
                                       self.current_file, self.current_line)

            self.state.condition_stack.pop()
            already = self.state.any_taken[-1]
            outer_active = (
                len(self.state.condition_stack) == 0
                or all(self.state.condition_stack)
            )
            if not already and outer_active:
                self.state.condition_stack.append(True)
                self.state.any_taken[-1] = True
            else:
                self.state.condition_stack.append(False)

            self.state.seen_else[-1] = True

        elif directive == 'endif':
            if not self.state.condition_stack:
                raise PreprocessorError("#endif without #if",
                                       self.current_file, self.current_line)
            self.state.condition_stack.pop()
            self.state.seen_else.pop()
            self.state.any_taken.pop()

        return None

    def _evaluate_condition(self, expr: str) -> bool:
        """Evaluate a preprocessor condition expression."""
        return bool(self._evaluate_pp_expression(expr))

    @staticmethod
    def _c_attribute_version(match):
        name, scoped = match.groups()
        if scoped is not None:
            return "0"
        if len(name) > 4 and name.startswith("__") and name.endswith("__"):
            name = name[2:-2]
        return _C_ATTRIBUTE_VERSIONS.get(name, "0")

    def _evaluate_pp_expression(self, expr: str):
        """Evaluate the expression shared by #if and #embed limit."""
        expr = expr.strip()
        if not expr:
            raise PreprocessorError("Empty condition in #if",
                                   self.current_file, self.current_line)

        # Strip C/C++ comments from the condition.  Real preprocessors
        # remove comments before tokenizing the directive, so `#if 0 // x`
        # is just `#if 0`.  Without this, the tail trips up the Python
        # eval (e.g. it parses `// x` as floor-division).
        expr = re.sub(r'/\*.*?\*/', ' ', expr)
        expr = re.sub(r'//.*$', '', expr)
        expr = expr.strip()
        if not expr:
            raise PreprocessorError("Empty condition in #if",
                                   self.current_file, self.current_line)

        # Handle __has_include(<h>) / __has_include_next(...) BEFORE
        # macro expansion (the header-name argument is not expanded)
        # and before the generic IDENT(...)->0 elision below.
        expr = self._expand_has_include(expr)

        # Handle defined() and defined NAME
        expr = self._expand_defined(expr)

        # Expand macros in the expression
        expr = self._expand_macros(expr)
        expr = self._expand_has_include(expr)
        expr = re.sub(
            r'\b__has_c_attribute\s*\(\s*([A-Za-z_]\w*)'
            r'(?:\s*::\s*([A-Za-z_]\w*))?\s*\)',
            self._c_attribute_version, expr,
        )
        if '"' in expr and any(kind == "lit" and token.lstrip("LuU8").startswith('"')
                               for kind, token in self._pp_tokens(expr)):
            raise PreprocessorError("string literal in preprocessor integer expression",
                                    self.current_file, self.current_line)

        # Replace character literals (`'x'`, `L'x'`, `'\400'`, `'\xff'`,
        # etc.) with their integer values so Python can evaluate them.
        # Done BEFORE identifier elision so the optional L/u/U prefix
        # isn't first stomped to 0.
        def _char_to_int(m: "re.Match") -> str:
            body = m.group(2)
            if body.startswith("\\"):
                esc = body[1:]
                if esc == "n": return "10"
                if esc == "t": return "9"
                if esc == "r": return "13"
                if esc == "0": return "0"
                if esc == "\\": return "92"
                if esc == "'": return "39"
                if esc == '"': return "34"
                if esc == "a": return "7"
                if esc == "b": return "8"
                if esc == "f": return "12"
                if esc == "v": return "11"
                if esc == "?": return "63"
                if esc.startswith(("x{", "o{")):
                    from ._const import delimited_escape
                    escape = delimited_escape(body, 0)
                    if escape is not None and escape[1] == len(body):
                        return str(escape[0])
                if esc.startswith("x"):
                    return str(int(esc[1:], 16))
                if esc[0].isdigit():
                    return str(int(esc, 8))
                return "0"
            return str(ord(body))
        expr = re.sub(
            r"(L|u8|u|U)?'((?:\\.|[^'\\])+)'",
            _char_to_int, expr,
        )

        # C23 6.10.2: `true` is 1 in a #if expression (`false` is 0, as
        # is every other name).
        expr = re.sub(r'\btrue\b', '1', expr)

        # Replace remaining identifiers with 0 (undefined macros)
        # First handle function-like calls on undefined macros: IDENT(...) -> 0
        # This prevents "0(args)" which Python can't evaluate
        ident = identifier_pattern(expr)
        cont = continuation_pattern(expr)
        while True:
            new_expr = re.sub(rf'(?<!{cont}){ident}\s*\([^()]*\)', '0', expr)
            if new_expr == expr:
                break
            expr = new_expr
        # Then replace any remaining simple identifiers
        expr = re.sub(rf'(?<!{cont}){ident}', '0', expr)

        # Strip C integer suffixes (L, U, LL, UL, ULL, etc.) before eval.
        # Covers both decimal (`42UL`) and hex (`0x80U`) literals — lwIP's
        # debug.h uses `0x00U` / `0x80U` etc. and the regex below would
        # otherwise leave the suffix in place since `\b\d+` doesn't span
        # the `0x` prefix.
        expr = re.sub(r'\b(0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+|\d+)[UuLl]+\b',
                      r'\1', expr)

        # Evaluate the expression
        try:
            # Use Python's eval with restricted globals
            # Support C-style operators
            # Note: C's || and && return 1 or 0, not the actual values like Python
            # We need custom handling to preserve both short-circuit and 1/0 semantics
            expr = self._convert_logical_ops(expr)
            # Handle != before replacing ! with not, to avoid breaking !=
            # Use a placeholder to preserve !=
            expr = expr.replace('!=', ' __NE__ ')
            expr = expr.replace('!', ' not ')
            expr = expr.replace(' __NE__ ', '!=')

            # Convert C ternary (cond ? then : else) to Python (then if cond else else)
            expr = self._convert_ternary(expr)

            return eval(expr, {"__builtins__": {}}, {})
        except Exception as e:
            raise PreprocessorError(f"Invalid condition expression: {expr} ({e})",
                                   self.current_file, self.current_line)

    def _convert_ternary(self, expr: str) -> str:
        """Convert C ternary (cond ? then : else) to Python (then if cond else else)."""
        # Find and convert ternary operators from innermost out
        while '?' in expr:
            # Find the first ? and its matching :
            q_pos = expr.find('?')
            if q_pos == -1:
                break

            # Find the matching : (accounting for nested ternaries)
            depth = 0
            colon_pos = -1
            for i in range(q_pos + 1, len(expr)):
                if expr[i] == '?':
                    depth += 1
                elif expr[i] == ':':
                    if depth == 0:
                        colon_pos = i
                        break
                    depth -= 1

            if colon_pos == -1:
                break

            # Find where the condition starts (work backwards from ?).
            # In C, `?:` has LOWER precedence than every binary
            # operator except `,` and assignment. So when walking
            # back from `?`, operators like `==`, `<`, `&&`, `||`,
            # `+`, etc. are all INSIDE the condition — don't stop
            # at them. Stop only at:
            #   * an unmatched `(` (the cond is inside it)
            #   * `,` (comma operator) at depth 0
            #   * the start of the expression
            cond_start = 0
            paren_depth = 0
            for i in range(q_pos - 1, -1, -1):
                c = expr[i]
                if c == ')':
                    paren_depth += 1
                elif c == '(':
                    if paren_depth == 0:
                        cond_start = i + 1
                        break
                    paren_depth -= 1
                elif paren_depth == 0 and c == ',':
                    cond_start = i + 1
                    break

            # Find where the else part ends. Same precedence
            # reasoning — keep going past `==`/`<`/etc., stop only
            # at unmatched `)`, `,`, or end of expression.
            else_end = len(expr)
            paren_depth = 0
            for i in range(colon_pos + 1, len(expr)):
                c = expr[i]
                if c == '(':
                    paren_depth += 1
                elif c == ')':
                    if paren_depth == 0:
                        else_end = i
                        break
                    paren_depth -= 1
                elif paren_depth == 0 and c == ',':
                    else_end = i
                    break

            cond = expr[cond_start:q_pos].strip()
            then_part = expr[q_pos + 1:colon_pos].strip()
            else_part = expr[colon_pos + 1:else_end].strip()

            # Convert to Python: (then if cond else else)
            replacement = f'({then_part} if {cond} else {else_part})'
            expr = expr[:cond_start] + replacement + expr[else_end:]

        return expr

    def _convert_logical_ops(self, expr: str) -> str:
        """Convert C's && and || to Python equivalents that return 1 or 0.

        C's || returns 1 if either operand is true, 0 otherwise.
        Python's 'or' returns the first truthy value or the last value.
        We need to preserve short-circuit evaluation while returning 1/0.

        Strategy: Use Python's conditional expression
        a || b  ->  (1 if (a) else (1 if (b) else 0))
        a && b  ->  (1 if ((a) and (b)) else 0)
        """
        # Process || and && from left to right, respecting parentheses
        # This is a simple tokenizer approach
        result = []
        i = 0
        while i < len(expr):
            if expr[i:i+2] == '||':
                # Found ||, need to wrap the left and right operands
                # For simplicity, use Python's truthiness with explicit 1/0 result
                # We'll process this after collecting all operators
                result.append(' or ')
                i += 2
            elif expr[i:i+2] == '&&':
                result.append(' and ')
                i += 2
            else:
                result.append(expr[i])
                i += 1

        expr = ''.join(result)

        # Now wrap the entire expression to normalize or/and results to 1/0
        # This is done by replacing 'a or b' with '(1 if (a) else (1 if (b) else 0))'
        # and 'a and b' with '(1 if (a) and (b) else 0)'
        # However, this gets complex with nested expressions.
        #
        # Simpler approach: wrap each 'or' subexpression
        # But we need to handle precedence: and binds tighter than or

        # For now, use a simpler fix: make the result boolean by wrapping
        # We'll fix the most common case: expr || expr where we need 1, not the value
        # Use custom evaluation that normalizes 'or' results

        # Actually, the cleanest solution is to provide helper functions in eval context
        # But that doesn't work with short-circuit. Let's try a different approach.

        # Use recursive conversion for each || and &&
        expr = self._normalize_or(expr)
        expr = self._normalize_and(expr)

        return expr

    def _normalize_or(self, expr: str) -> str:
        """Convert a || b to (1 if (a) else (1 if (b) else 0)) preserving short-circuit."""
        # First, recursively process any parenthesized subexpressions
        result = []
        i = 0
        while i < len(expr):
            if expr[i] == '(':
                # Find matching close paren
                depth = 1
                start = i
                i += 1
                while i < len(expr) and depth > 0:
                    if expr[i] == '(':
                        depth += 1
                    elif expr[i] == ')':
                        depth -= 1
                    i += 1
                # Recursively process the content inside parens
                inner = expr[start+1:i-1]
                inner = self._normalize_or(inner)
                inner = self._normalize_and(inner)
                result.append('(' + inner + ')')
            else:
                result.append(expr[i])
                i += 1
        expr = ''.join(result)

        # Split by top-level 'or' into parts
        paren_depth = 0
        or_positions = []
        i = 0
        while i < len(expr):
            c = expr[i]
            if c == '(':
                paren_depth += 1
            elif c == ')':
                paren_depth -= 1
            elif paren_depth == 0 and expr[i:i+4] == ' or ':
                or_positions.append(i)
            i += 1

        if not or_positions:
            return expr

        # Split into parts first, then build nested ternary
        parts = []
        last_end = 0
        for pos in or_positions:
            parts.append(expr[last_end:pos])
            last_end = pos + 4
        parts.append(expr[last_end:])

        # Build nested ternary from right to left
        # (1 if (a) else (1 if (b) else (1 if (c) else 0)))
        result_expr = '0'
        for part in reversed(parts):
            result_expr = f'(1 if ({part}) else {result_expr})'

        return result_expr

    def _normalize_and(self, expr: str) -> str:
        """Convert a and b to (1 if (a) and (b) else 0)."""
        # Find 'and' at the top level (not inside parentheses)
        paren_depth = 0
        and_positions = []
        i = 0
        while i < len(expr):
            c = expr[i]
            if c == '(':
                paren_depth += 1
            elif c == ')':
                paren_depth -= 1
            elif paren_depth == 0 and expr[i:i+5] == ' and ':
                and_positions.append(i)
            i += 1

        if not and_positions:
            return expr

        # Split by 'and' and wrap
        parts = []
        last_end = 0
        for pos in and_positions:
            parts.append(expr[last_end:pos])
            last_end = pos + 5
        parts.append(expr[last_end:])

        # Build the and expression with proper parentheses
        if len(parts) == 2:
            return f'(1 if ({parts[0]}) and ({parts[1]}) else 0)'
        else:
            # Multiple ands: (1 if (a) and (b) and (c) else 0)
            wrapped = ' and '.join(f'({p})' for p in parts)
            return f'(1 if {wrapped} else 0)'

    def _expand_defined(self, expr: str) -> str:
        """Expand defined() operator in expression."""
        # defined(NAME)
        ident = identifier_pattern(expr)
        expr = re.sub(
            rf'\bdefined\s*\(\s*({ident})\s*\)',
            lambda m: '1' if m.group(1) in self.macros else '0',
            expr
        )
        # defined NAME
        expr = re.sub(
            rf'\bdefined\s+({ident})',
            lambda m: '1' if m.group(1) in self.macros else '0',
            expr
        )
        return expr

    # A function-like macro name that the scan met with another token after
    # it (not `(`) is not a call (C23 6.10.5.1: the next preprocessing token
    # must be `(`).  `f EMPTY (1)` stays `f (1)` although EMPTY expands to
    # nothing.  The mention is marked `\x01\x03f\x02`, so that the next
    # pass over the text leaves the mention alone.  The mark is a blue-paint
    # sentinel with a \x03 in front of the name.
    _SKIP_MARK = re.compile('\x01\x03([^\x02]*)\x02')

    def _expand_macros(self, text: str, strip_marks: bool = False) -> str:
        """Expand all macros in text.

        `strip_marks` (an argument that is expanded before it goes into a
        body) takes the skip marks off at the end: the rescan of the body
        decides again, with the text after the call in view.

        Multi-pass with blue-painting: each expansion of a function-
        like macro X marks any X mentions in its result with sentinel
        characters (`\\x01X\\x02`) so the rescan doesn't re-expand X
        itself. This handles self-referential macros like
        `#define check(t) check(QUOTE(t), ...)` while still allowing
        the standard "rescan picks up new macro names" rule (e.g.
        `CAT(A,B)(x)` where the paste produces `AB` and `AB(x)` then
        expands).
        """
        max_iterations = 100
        self._exp_depth = getattr(self, '_exp_depth', 0) + 1
        try:
            for _ in range(max_iterations):
                new_text = self._expand_macros_once(text)
                if new_text == text:
                    break
                text = new_text
        finally:
            self._exp_depth -= 1
        # Strip sentinels only at the outermost call.  A nested call
        # (an argument, a body) keeps them: a painted name must stay
        # painted when the text goes into an outer rescan.
        if self._exp_depth:
            if strip_marks:
                text = self._SKIP_MARK.sub(r'\1', text)
            return text
        return (text.replace("\x01", "").replace("\x02", "")
                .replace("\x03", ""))

    _TAIL_TOK = re.compile(r'(?:[\w.]+|[^\w\s"\'\x01\x02\x03]{1,3})$')
    _HEAD_TOK = re.compile(r'[\w.]+|[^\w\s"\'\x01\x02\x03]{1,3}')

    @classmethod
    def _would_glue(cls, left: str, right: str) -> bool:
        """True if the last token of `left` and the first token of
        `right`, written with no space between, read as other tokens
        (`int` `x` as `intx`, `-` `-1` as `--1`).  A macro expansion
        and the text around it are separate tokens (C23 6.10.4.1)."""
        if not left or not right:
            return False
        if left[-1] == '\x02':
            k = left.rfind('\x01')
            tail = left[k + 1:-1].lstrip('\x03') if k >= 0 else ''
        else:
            m = cls._TAIL_TOK.search(left)
            tail = m.group() if m else ''
        if right[0] == '\x01':
            k = right.find('\x02')
            head = right[1:k].lstrip('\x03') if k > 0 else ''
        else:
            m = cls._HEAD_TOK.match(right)
            head = m.group() if m else ''
            if not head and right[0] in '"\'':
                return tail in ('L', 'u', 'U', 'u8')
        if not tail or not head:
            return False
        n = (len(cls._pp_tokens(tail)) + len(cls._pp_tokens(head)))
        return len(cls._pp_tokens(tail + head)) < n

    def _join_expansion(self, result: list, expanded: str, rest: str) -> str:
        """`expanded` with a space on each side where it would glue to
        the text already in `result` or to `rest` (the text after)."""
        left = ''.join(result[-3:])[-64:]
        if expanded and self._would_glue(left, expanded):
            expanded = ' ' + expanded
        ctx = (left + expanded)[-64:]
        if self._would_glue(ctx, rest[:64]):
            expanded += ' '
        return expanded

    def _expand_macros_once(self, text: str) -> str:
        """Single pass of macro expansion."""
        result = []
        i = 0
        identifier = re.compile(identifier_pattern(text))

        while i < len(text):
            # Skip blue-paint sentinels: `\x01<name>\x02` is a previously-
            # expanded macro mention; emit the name verbatim and don't
            # re-scan it.
            if text[i] == '\x01':
                j = text.find('\x02', i + 1)
                if j < 0:
                    result.append(text[i:])
                    i = len(text)
                else:
                    result.append(text[i:j + 1])
                    i = j + 1
                continue
            # Skip /* … */ block comments and // line comments FIRST,
            # before string-literal detection — an apostrophe inside a
            # `//` comment ("viewer's side") would otherwise open a
            # bogus character literal that swallows the rest of the
            # input. Macros named inside a comment must NOT be expanded
            # either; the verbatim emit also keeps `*/` from corrupting
            # any expansion that contains it.
            if text[i] == '/' and i + 1 < len(text):
                nxt = text[i + 1]
                if nxt == '*':
                    j = text.find('*/', i + 2)
                    if j < 0:
                        result.append(text[i:])
                        i = len(text)
                    else:
                        result.append(text[i:j + 2])
                        i = j + 2
                    continue
                if nxt == '/':
                    j = text.find('\n', i + 2)
                    if j < 0:
                        result.append(text[i:])
                        i = len(text)
                    else:
                        result.append(text[i:j])
                        i = j
                    continue

            # Skip strings and character literals
            # C99 6.10.3.5p7 / 6.4.4.4 / 6.4.5: a string/char literal
            # is ONE preprocessing token *including* its optional
            # encoding prefix (`L`, `u`, `U`, `u8`). The prefix is not
            # subject to macro expansion. Without this, `#define L 1`
            # would mangle `L'x'` into `1'x'` (gcc-c-torture 970214-1).
            prefix_len = 0
            if (
                i + 1 < len(text)
                and text[i + 1] in '"\''
                and text[i] in "LuU"
            ):
                prefix_len = 1
            elif (
                i + 2 < len(text)
                and text[i + 2] in '"\''
                and text[i] == 'u' and text[i + 1] == '8'
            ):
                prefix_len = 2
            # The prefix must not be part of an identifier (it could
            # be e.g. `Lx'y'` where `Lx` is a name, not a prefix).
            if prefix_len and i > 0 and (
                text[i - 1].isalnum() or text[i - 1] == '_'
            ):
                prefix_len = 0
            if text[i] in '"\'' or prefix_len:
                start = i
                i += prefix_len
                quote = text[i]
                j = i + 1
                while j < len(text):
                    if text[j] == '\\' and j + 1 < len(text):
                        j += 2
                    elif text[j] == quote:
                        j += 1
                        break
                    else:
                        j += 1
                result.append(text[start:j])
                i = j
                continue

            # Recognize number tokens (including suffixes) as a unit so a
            # macro named `F` doesn't mangle `0.0F` into `0.0140`. C99
            # pp-numbers: digit (or `.` digit) followed by any sequence
            # of digits, letters, `_`, `.`, or sign-bearing exponent
            # (`e+10`, `p-3`).
            if (
                text[i].isdigit()
                or (
                    text[i] == '.'
                    and i + 1 < len(text)
                    and text[i + 1].isdigit()
                )
            ):
                j = i + 1
                while j < len(text):
                    c = text[j]
                    if c.isalnum() or c == '_' or c == '.':
                        j += 1
                    elif c in '+-' and j > 0 and text[j - 1] in 'eEpP':
                        # Exponent sign (e+10 / p-3).
                        j += 1
                    else:
                        break
                result.append(text[i:j])
                i = j
                continue

            # Look for identifier
            match = identifier.match(text, i)
            if match:
                name = match.group()
                end = match.end()

                if name in self.macros and name not in self.expanding:
                    macro = self.macros[name]

                    if macro.params is not None:
                        # Function-like macro - need arguments
                        args_match = self._parse_macro_args(text, end)
                        if args_match:
                            args, new_end = args_match
                            expanded = self._expand_function_macro(
                                macro, args, self._raw_args)
                            expanded = self._mark_trailing(
                                expanded, text[new_end:])
                            expanded = self._join_expansion(
                                result, expanded, text[new_end:])
                            result.append(expanded)
                            i = new_end
                            continue
                        # No arguments - don't expand.  A token that is not
                        # `(` follows: the name is not a call, whatever the
                        # next pass makes of the text after it.
                        k = end
                        while k < len(text) and text[k] in ' \t\n\r':
                            k += 1
                        if (k < len(text) and text[k] != '('
                                and not text.startswith(('/*', '//'), k)):
                            result.append(f'\x01\x03{name}\x02')
                            i = end
                            continue
                    else:
                        # Object-like macro
                        self.expanding.add(name)
                        body = macro.body
                        if name == '__COUNTER__' and macro.is_predefined:
                            body = str(self._counter)
                            self._counter += 1
                        if '##' in body:
                            body = self._paste_tokens(self._pp_tokens(body))
                        expanded = self._expand_macros(body)
                        self.expanding.discard(name)
                        # Blue-paint the name in its own expansion, so
                        # `#define b (b+1)` stops after one step.
                        expanded = self._paint(expanded, name)
                        tail = self._trailing_call_name(expanded, text[end:])
                        if tail:
                            # `g(w)` with `#define g f`: the call of f
                            # reads its arguments from the source text.
                            expanded = expanded[:len(expanded) - len(tail)]
                            expanded = self._join_expansion(
                                result, expanded, tail)
                            result.append(expanded)
                            text = tail + text[end:]
                            i = 0
                            continue
                        expanded = self._mark_trailing(expanded, text[end:])
                        expanded = self._join_expansion(
                            result, expanded, text[end:])
                        result.append(expanded)
                        i = end
                        continue

                result.append(name)
                i = end
            else:
                result.append(text[i])
                i += 1

        return ''.join(result)

    def _mark_trailing(self, expanded: str, rest: str) -> str:
        """`expanded` ends with the name of a function-like macro and a
        token that is not `(` follows in `rest`: the name is not a call
        (`obj EMPTY (4)` with `#define obj g`).  Mark the name."""
        m = self._trailing_identifier(expanded, spaces=True)
        if not m:
            return expanded
        mac = self.macros.get(m.group(1))
        if mac is None or mac.params is None or m.group(1) in self.expanding:
            return expanded
        r = rest.lstrip(' \t\n\r')
        if not r or r[0] == '(' or r.startswith(('/*', '//')):
            return expanded
        return (expanded[:m.start()] + f'\x01\x03{m.group(1)}\x02'
                + m.group(2))

    def _trailing_call_name(self, expanded: str, rest: str) -> str:
        """The name of a function-like macro that ends `expanded` when
        `rest` goes on with `(`; else an empty string."""
        m = self._trailing_identifier(expanded)
        if not m:
            return ''
        mac = self.macros.get(m.group(1))
        if (mac is None or mac.params is None
                or m.group(1) in self.expanding):
            return ''
        if not rest.lstrip(' \t\n\r').startswith('('):
            return ''
        return m.group(1)

    @staticmethod
    def _trailing_identifier(text, spaces=False):
        ident = identifier_pattern(text)
        cont = continuation_pattern(text)
        tail = r"([ \t\n\r]*)" if spaces else ""
        return re.search(rf"(?<!{cont})(?<![.\x01\x02\x03])({ident}){tail}$", text)

    @staticmethod
    def _paint(text: str, name: str) -> str:
        """Mark each mention of `name` in `text` so that the rescan
        does not expand the mention again."""
        if name not in text:
            return text
        cont = continuation_pattern(text)
        return re.sub(rf'(?<!{cont})(?<![\x01\x03]){re.escape(name)}(?!{cont}|\x02)',
                      f'\x01{name}\x02', text)

    def _parse_macro_args(self, text: str, start: int) -> Optional[tuple[list[str], int]]:
        """Parse macro arguments starting at position. Returns (args, end_pos) or None."""
        # Skip whitespace (including newlines for multi-line macro args)
        i = start
        while i < len(text) and text[i] in ' \t\n\r':
            i += 1

        if i >= len(text) or text[i] != '(':
            return None

        i += 1  # Skip '('
        args = []
        raw = []            # the same arguments, white space kept
        current_arg = []
        paren_depth = 1

        while i < len(text) and paren_depth > 0:
            ch = text[i]

            # Comments first — period code happily writes things like
            # `// viewer's side` inside the macro's brace block, and we
            # must not let the apostrophe inside the comment open a
            # bogus char literal that swallows the close-paren. Drop
            # the comment text entirely (replace with a single space)
            # so subsequent newline-to-space conversion doesn't fuse
            # the comment text into the active code line.
            if ch == '/' and i + 1 < len(text) and text[i + 1] == '/':
                end = text.find('\n', i + 2)
                if end < 0:
                    end = len(text)
                current_arg.append(' ')
                i = end
                continue
            if ch == '/' and i + 1 < len(text) and text[i + 1] == '*':
                end = text.find('*/', i + 2)
                if end < 0:
                    end = len(text)
                else:
                    end += 2
                current_arg.append(' ')
                i = end
                continue

            if ch == '(':
                paren_depth += 1
                current_arg.append(ch)
            elif ch == ')':
                paren_depth -= 1
                if paren_depth > 0:
                    current_arg.append(ch)
            elif ch == ',' and paren_depth == 1:
                args.append(''.join(current_arg).strip())
                raw.append(''.join(current_arg))
                current_arg = []
            elif ch in '"\'':
                # Handle string/char literal
                quote = ch
                current_arg.append(ch)
                i += 1
                while i < len(text):
                    if text[i] == '\\' and i + 1 < len(text):
                        current_arg.append(text[i:i+2])
                        i += 2
                        continue
                    current_arg.append(text[i])
                    if text[i] == quote:
                        break
                    i += 1
            elif ch in '\n\r':
                # Multi-line macro args: treat newlines as spaces
                current_arg.append(' ')
            else:
                current_arg.append(ch)

            i += 1

        if paren_depth != 0:
            return None

        # Add last argument
        if current_arg or args:
            args.append(''.join(current_arg).strip())
            raw.append(''.join(current_arg))
        self._raw_args = raw

        return (args, i)

    def _expand_function_macro(self, macro: Macro, args: list[str],
                               raw: Optional[list] = None) -> str:
        """Expand a function-like macro with given arguments.  `raw`
        has the same arguments with their white space: `#__VA_ARGS__`
        keeps one space where the source had white space."""
        body = macro.body
        raw = list(raw) if raw is not None else list(args)

        # Handle variadic macros
        if macro.is_variadic:
            if len(args) < len(macro.params):
                args.extend([''] * (len(macro.params) - len(args)))
            # __VA_ARGS__ or the variadic parameter gets remaining args
            nfix = len(macro.params) - 1
            raw = (raw + [''] * len(args))[:len(args)]
            args = args[:nfix] + [','.join(raw[nfix:])]

        # Pad or truncate args to match params
        while len(args) < len(macro.params):
            args.append('')

        # For non-#/## uses, parameter values are macro-expanded before
        # substitution into the body (C23 6.10.5.2).  A parameter next to
        # `##` and the operand of `#` use the unexpanded argument.
        # An argument is expanded when the body asks for its value, so an
        # argument that only `#` or `##` use does not step __COUNTER__.
        expanded_args = _LazyArgs(self, args)
        # The replacement list is a list of preprocessing tokens.  A
        # parameter is replaced only where the token is an identifier
        # (C23 6.10.5): the text of a string literal or of a character
        # constant is never touched.  All parameters are replaced at
        # the same time.
        body = self._substitute_body(macro, args, expanded_args)

        # Mark macro as being expanded to prevent recursion
        self.expanding.add(macro.name)
        result = self._expand_macros(body)
        self.expanding.discard(macro.name)

        # Blue-paint any remaining mentions of `macro.name` in the
        # result so the outer rescan doesn't re-expand them. Skip
        # mentions already inside an existing sentinel pair (defensive).
        return self._paint(result, macro.name)

    # Preprocessing tokens of a replacement list or of an argument.
    # Order matters: comments, then literals (with their encoding
    # prefix), then blue-paint sentinels, numbers, identifiers.
    _PP_TOKEN = re.compile(
        r"""(?P<ws>[ \t\n\r\f\v]+|/\*.*?\*/|//[^\n]*)
          |(?P<lit>(?:u8|u|U|L)?(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))
          |(?P<sent>\x01[^\x02]*\x02)
          |(?P<num>\.?[0-9](?:[eEpP][+-]|'[A-Za-z0-9_]|[A-Za-z0-9_.])*)
          |(?P<id>[A-Za-z_][A-Za-z0-9_]*)
          |(?P<paste>\#\#)
          |(?P<other>\.\.\.|<<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||::
                    |[*/%+\-&^|]=|.)""",
        re.VERBOSE | re.DOTALL)

    @classmethod
    @lru_cache(maxsize=1)
    def _unicode_pp_tokens(cls):
        return re.compile(cls._PP_TOKEN.pattern.replace(
            ASCII_IDENTIFIER, identifier_pattern("é")), cls._PP_TOKEN.flags)

    @classmethod
    def _pp_tokens(cls, text: str) -> list:
        """Split text into (kind, text) preprocessing tokens.  A run of
        white space or a comment is one ('ws', ' ') token."""
        out = []
        pattern = cls._PP_TOKEN if text.isascii() else cls._unicode_pp_tokens()
        for m in pattern.finditer(text):
            kind = m.lastgroup
            if kind == 'ws':
                if out and out[-1][0] == 'ws':
                    continue
                out.append(('ws', ' '))
            else:
                out.append((kind, m.group()))
        return out

    @classmethod
    def _stringify(cls, arg: str) -> str:
        """The `#` operator: spell the argument as a string literal.
        White space between tokens becomes one space; only a `\\` or
        `"` inside a string literal or character constant is escaped."""
        parts = []
        for kind, txt in cls._pp_tokens(arg.replace('\x01', '').replace('\x02', '').replace('\x03', '')):
            if kind == 'lit':
                txt = txt.replace('\\', '\\\\').replace('"', '\\"')
            parts.append(txt)
        return '"' + ''.join(parts).strip() + '"'

    def _substitute_body(self, macro: Macro, args: list, expanded: list) -> str:
        """Replace the parameters of a function-like macro in its
        replacement list, then apply `#`, `##` and `__VA_OPT__`."""
        toks = self._pp_tokens(macro.body)
        param_idx = {p: i for i, p in enumerate(macro.params)}
        has_va = macro.is_variadic
        va_present = has_va and re.sub(r'[\x01\x02\x03\s]', '', expanded[-1]) != ''

        def nonws(lst, i, step):
            i += step
            while 0 <= i < len(lst) and lst[i][0] == 'ws':
                i += step
            return i

        def va_opt_end(lst, j):
            """Index of the `)` that closes the `(` at lst[j], or -1."""
            depth = 0
            for k in range(j, len(lst)):
                if lst[k] == ('other', '('):
                    depth += 1
                elif lst[k] == ('other', ')'):
                    depth -= 1
                    if depth == 0:
                        return k
            return -1

        def subst(lst, raw=False):
            out = []
            i = 0
            while i < len(lst):
                kind, txt = lst[i]
                if kind == 'other' and txt == '#':
                    j = nonws(lst, i, 1)
                    # C23 6.10.5.2: `#__VA_OPT__(...)` spells the
                    # replacement of __VA_OPT__ as a string literal.  Its
                    # parameters are replaced as in any replacement list
                    # (an argument is macro-expanded unless `##` is
                    # next to it); the other names are not expanded.
                    if (has_va and j < len(lst)
                            and lst[j] == ('id', '__VA_OPT__')):
                        j2 = nonws(lst, j, 1)
                        k = (va_opt_end(lst, j2)
                             if j2 < len(lst) and lst[j2] == ('other', '(')
                             else -1)
                        if k >= 0:
                            if va_present:
                                inner = self._paste_tokens(
                                    subst(lst[j2 + 1:k], raw))
                                out.append(('lit', self._stringify(inner)))
                            else:
                                out.append(('lit', '""'))
                            i = k + 1
                            continue
                    if j < len(lst) and lst[j][0] == 'id' and lst[j][1] in param_idx:
                        out.append(('lit', self._stringify(args[param_idx[lst[j][1]]])))
                        i = j + 1
                        continue
                if kind == 'id' and txt == '__VA_OPT__' and has_va:
                    j = nonws(lst, i, 1)
                    if j < len(lst) and lst[j] == ('other', '('):
                        depth = 0
                        k = j
                        while k < len(lst):
                            if lst[k] == ('other', '('):
                                depth += 1
                            elif lst[k] == ('other', ')'):
                                depth -= 1
                                if depth == 0:
                                    break
                            k += 1
                        if k < len(lst):
                            if va_present:
                                out.extend(subst(lst[j + 1:k], raw))
                            else:
                                out.append(('pm', ''))
                            i = k + 1
                            continue
                if kind == 'id' and txt in param_idx:
                    n = param_idx[txt]
                    p = nonws(lst, i, -1)
                    q = nonws(lst, i, 1)
                    near_paste = ((p >= 0 and lst[p][0] == 'paste')
                                  or (q < len(lst) and lst[q][0] == 'paste'))
                    if near_paste or raw:
                        rt = self._pp_tokens(args[n])
                        # trim edge white space of the operand
                        while rt and rt[0][0] == 'ws':
                            rt.pop(0)
                        while rt and rt[-1][0] == 'ws':
                            rt.pop()
                        out.extend(rt if rt else [('pm', '')])
                    else:
                        out.append(('chunk', expanded[n]))
                    i += 1
                    continue
                out.append((kind, txt))
                i += 1
            return out

        out = subst(toks)
        return self._paste_tokens(out)

    def _paste_tokens(self, out: list) -> str:
        """Apply every `##` (left to right), drop placemarkers and join."""
        i = 0
        while i < len(out):
            if out[i][0] != 'paste':
                i += 1
                continue
            l = i - 1
            while l >= 0 and out[l][0] == 'ws':
                l -= 1
            r = i + 1
            while r < len(out) and out[r][0] == 'ws':
                r += 1
            if l < 0 or r >= len(out):
                # stray ## at an edge: drop the operator
                del out[i]
                continue
            lt, rt = out[l], out[r]
            if lt == ('other', ',') and rt[0] == 'pm':
                # GNU: `, ## empty` drops the comma
                out[l:r + 1] = [('pm', '')]
            elif lt == ('other', ','):
                # GNU: `, ## args` keeps the comma and does not paste
                del out[i]
                continue
            else:
                if lt[0] == 'pm':
                    new = rt
                elif rt[0] == 'pm':
                    new = lt
                else:
                    # The result of `##` is a NEW token, open to further
                    # macro replacement (C23 6.10.5.3p3).  The paint on
                    # an operand belongs to that operand and does not
                    # pass to the result: Boost.Preprocessor pastes
                    # `CHECK_` onto a painted macro name to make the name
                    # of another macro, and calls that macro.
                    if lt[0] == 'sent':
                        lt = ('id', lt[1].strip('\x01\x02\x03'))
                    if rt[0] == 'sent':
                        rt = ('id', rt[1].strip('\x01\x02\x03'))
                    joined = lt[1] + rt[1]
                    if "\\" in joined and re.search(
                            r"\\(?:u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|u\{[0-9a-fA-F]+\})",
                            joined):
                        raise PreprocessorError("token pasting cannot form a universal character name",
                                                self.current_file, self.current_line)
                    new = ('id' if lt[0] in ('id', 'num') else 'other', joined)
                out[l:r + 1] = [new]
            i = l
        # Join.  Two tokens that were separate must not fuse into one
        # (`+` and `+` from `Q(+,)+`, or `-` and `-1`): a space goes
        # between them when lexing their text together gives another
        # token list.
        res = []
        prev_last = None
        for kind, txt in out:
            if kind == 'pm' or txt == '':
                continue
            if kind == 'ws':
                prev_last = None
                res.append(' ')
                continue
            first = last = txt
            if kind == 'chunk':
                tl = [t for t in Preprocessor._pp_tokens(txt) if t[0] != 'ws']
                if not tl:
                    continue
                first, last = tl[0][1], tl[-1][1]
                if txt[0].isspace():
                    prev_last = None
                trailing_ws = txt[-1].isspace()
            else:
                trailing_ws = False
            if prev_last is not None:
                again = [t[1] for t in Preprocessor._pp_tokens(prev_last + first)]
                if not (len(again) >= 2 and again[0] == prev_last):
                    res.append(' ')
            res.append(txt)
            prev_last = None if trailing_ws else last
        return ''.join(res)

    def _process_pragma(self, args: str) -> None:
        """Process #pragma directive."""
        args = args.strip()

        # Handle push_macro("name")
        match = re.match(r'push_macro\s*\(\s*"([^"]+)"\s*\)', args)
        if match:
            macro_name = match.group(1)
            # Push current definition (or None if undefined) onto stack
            if macro_name not in self.macro_stack:
                self.macro_stack[macro_name] = []
            current_def = self.macros.get(macro_name)
            self.macro_stack[macro_name].append(current_def)
            return None

        # Handle pop_macro("name")
        match = re.match(r'pop_macro\s*\(\s*"([^"]+)"\s*\)', args)
        if match:
            macro_name = match.group(1)
            # Pop definition from stack and restore it
            if macro_name in self.macro_stack and self.macro_stack[macro_name]:
                old_def = self.macro_stack[macro_name].pop()
                if old_def is None:
                    # Was undefined - remove it
                    if macro_name in self.macros:
                        del self.macros[macro_name]
                else:
                    # Restore previous definition
                    self.macros[macro_name] = old_def
            return None

        # Handle #pragma printf int|long|llong|float|all
        match = re.match(r'printf\s+(.+)', args)
        if match:
            features = {f.strip() for f in match.group(1).split()}
            valid = {'int', 'long', 'llong', 'float', 'all'}
            features &= valid
            if features:
                if self.printf_features is None:
                    self.printf_features = features
                else:
                    self.printf_features |= features
            return None

        # Handle #pragma scanf int|long|llong|float|all
        match = re.match(r'scanf\s+(.+)', args)
        if match:
            features = {f.strip() for f in match.group(1).split()}
            valid = {'int', 'long', 'llong', 'float', 'all'}
            features &= valid
            if features:
                if self.scanf_features is None:
                    self.scanf_features = features
                else:
                    self.scanf_features |= features
            return None

        # Handle #pragma uc80 <verb> <args>: recorded for the driver.
        match = re.match(r'uc80\s+([A-Za-z_]\w*)\s*(.*)$', args)
        if match:
            words = [w for w in re.split(r'[\s,]+', match.group(2).strip()) if w]
            self.target_pragmas.append(
                (match.group(1), words, self.current_file, self.current_line))
            return None

        # Other pragmas are ignored
        return None

    def _process_line(self, args: str) -> None:
        """Process #line directive: ``#line digit-sequence ["file"]``
        (C23 6.10.8.1; the digits are decimal, and at most 2147483647)."""
        match = re.match(r'(\d+)(?![\w.])(?:\s+"([^"]*)")?\s*$', args.strip())
        if not match:
            raise PreprocessorError(
                f"#line needs a decimal line number and an optional file "
                f"name in quotes: #line {args.strip()}",
                self.current_file, self.current_line)
        if int(match.group(1)) > 2147483647:
            raise PreprocessorError(
                f"#line number {match.group(1)} is greater than 2147483647",
                self.current_file, self.current_line)
        self.current_line = int(match.group(1)) - 1  # Will be incremented
        if match.group(2):
            self.current_file = match.group(2)
            self.macros["__FILE__"] = Macro("__FILE__", body=f'"{self.current_file}"', is_predefined=True)
        return None


def preprocess(source: str, filename: str = "<stdin>",
               include_paths: Optional[list[str]] = None) -> str:
    """Convenience function to preprocess source code."""
    pp = Preprocessor(include_paths)
    return pp.preprocess(source, filename)


def preprocess_file(filepath: str,
                    include_paths: Optional[list[str]] = None) -> str:
    """Convenience function to preprocess a file."""
    pp = Preprocessor(include_paths)
    return pp.preprocess_file(filepath)

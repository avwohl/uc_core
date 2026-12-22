# Changelog

All notable changes to uc_core land here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) for the public
surface (the `uc_core` Python API, the AST node shapes re-exported from
`uc_core.ast`, and the preprocessor).

## 0.6.1 — 2026-12-21

- Preserve strings and character constants when the parser removes
  attributes and DOS qualifiers. For example, the parser now keeps
  `"[[]]"` intact when a program reads nested JSON arrays.

## 0.6.0 — 2026-12-19

- Share the rules for integer literals, promotions and arithmetic conversions
  between the optimizer and the code generators. Use the target type widths.
- Share the analysis of calls, addresses, stores, ranges and loops.
  Each target supplies its own costs and selects the optional passes.
- Use a typed representation to prove how a bounded integer loop updates
  its variables. Each target selects the instructions for the loop.
- Check the type of a temporary variable that holds masked bits in a loop.
  Preserve the value that the C assignment stores.
- Check resolved structure members in casts for floating-point types.

## 0.5.0 — 2026-12-12

### Added

- Update the bundled C grammar and AST for additional declarations,
  expressions, and statements, including `_Countof`, case ranges, and
  declaration conditions.
- Validate Unicode identifiers and normalize universal character names
  in identifiers. Extend preprocessor handling of directives, token
  pasting, and integer expressions.

### Fixed

- The result of the `##` operator is a new token, and the rescan can expand it (C23 6.10.5.3). A macro name that had the "do not expand again" mark kept the mark when `##` joined the name to a different token. The new name then did not expand. This fault came with 0.4.2. Boost.Preprocessor shows the fault: `BOOST_PP_NOT_EQUAL(2, 2)` gave `BOOST_PP_NOT_EQUAL_CHECK_BOOST_PP_NOT_EQUAL_2 (1, BOOST_PP_NIL)`. It gives `0`. The tests are in `tests/test_macro_tokens.py`.

## 0.4.2 — 2026-11-04

### Fixed

- A self-named object-like macro that passes through the argument of a function-like macro expands once. `#define b (b+1)`, `#define f(x) x`: `f(b)` gives `(b+1)`, as before it gave `(((b+1)+1)+1)`. `#define z z[0]` with `f(z)` gives `z[0]`. The paint that marks the self-named token (blue paint) now stays on the text while an argument or a body is rescanned. The paint is taken off at the outer call only.
- A function-like macro that an object-like macro names (`#define g f`) reads the arguments of the call from the source text. `g(w)` with `#define w 0,1` and `#define f(a) a` gives `0,1` (it gave `0`). The C99 6.10.3.5 example `g(2+(3,4)-w)` gives `f(2 * (2+(3,4)-0,1))`. The same holds when a function-like macro expands to the name of another one.
- `Preprocessor.preprocess_file` reads a file that is not UTF-8 as Latin-1. It raised `UnicodeDecodeError`.
- A function-like macro whose result ends with the name of a function-like macro takes the `(` from the next source line (`ID(f)` newline `()`). The name is not a call when empty macros follow it and then `(` (`ID(f EMPTY) EMPTY ()`). A blank line or a comment line between the name and the `(` does not stop the call.
- Known limits that stay: Only the `-E` text has the `_Pragma` result. A compile still rejects the operator. A column in an error message after a tail-label colon is 2 too high, because the null statement adds ` ;`.
- A label can be the last item of a compound statement (C23 6.8.2). `case 1: }`, `default: }` and `{ L: }` parse. A `:` that a `}` follows directly gets a null statement (`_fill_tail_labels`). The line numbers stay. The AST has an `EmptyStmt` after the label. A `case` or `default` label before a declaration (`case 1: int y = 2;`) and a label before `static_assert` get a null statement in the same way. `case 1: T y;` with a typedef name `T` is found, and `case 1: T *y;` is not, because the text also reads as a product. A label before a declaration with an identifier label (`L: int y = 1;`) parsed before.
- A function-like macro name starts a call only when the next token in the source is `(`. `#define EMPTY` and `#define f(x) x`: `f EMPTY (1)` gives `f (1)`. `f LP 1 )` with `#define LP (` gives `f ( 1 )`. The expander marks the name (`\x01\x03name\x02`), so the next pass leaves the name alone. An argument that the expander expands before the body takes the marks off, so `ID(f EMPTY)(1)` still calls `f`. The `DEFER(A)()` idiom now gives `A ()`.
- An object-like macro that names a function-like macro (`#define obj f`) is a call when the `(` stands on the next source line. `obj` newline `(3)` gives `<3>`.
- `#__VA_OPT__(...)` (C23 6.10.5.2) gives a string literal. The C23 example `H3(, 0)` gives `""`. A parameter in the parentheses stands for its argument, as in any replacement list. The expander expands the argument unless `##` stands next to it. The other names stay as they are. `#define S(a, ...) #__VA_OPT__(a X __VA_ARGS__)` with `X` as 5 and `S(EMPTY, X)` gives `"X 5"`, as the host does.
- `__COUNTER__` gives 0, 1, 2, and so on, one step at each use. `#undef __COUNTER__` leaves the name as a plain identifier. An argument that only `#` or `##` uses does not step the counter, because an argument is now expanded when the body needs the value.
- `true` in a `#if` expression is 1 (C23 6.10.2). It was 0 when no header defined `true`.
- `Preprocessor.keep_pragmas` (default false). When true, `preprocess()` keeps `#pragma` lines in the text and turns `_Pragma("x")` into a `#pragma x` line, as a host `cc -E` does. A host sets the flag for `-E` only. The preprocessor records the pragma in both cases. The text for a compile does not change. Like clang, the output leaves out `once`, `push_macro` and `pop_macro`, in a `#pragma` line and in a `_Pragma` operator.
- The new tests are in `tests/test_tail_label.py` and `tests/test_macro_gaps.py`. A fixed text and the host `cc -E` give the same tokens for each macro case.
- The tests are in `tests/test_macro_tokens.py`.
- `resolved_to_legacy` keeps `volatile` for typedef names, struct, union and enum types. A cast such as `(volatile u8 *) 0x4300` or `(volatile struct dev *) 0x4300` lost the qualifier, so a codegen dropped the device access. The test is `tests/test_volatile_legacy_types.py`.

### Added

- C23 enumerations with a fixed underlying type (6.7.3.3): `enum e : unsigned char { ... };`, `enum e : T;` and the anonymous `enum : T { ... }`. The grammar has no such form, so `parse` takes the `: T` out of the text (`_strip_enum_fixed_types`) and attaches `unit._enum_fixed_types`: the tag of each such enumeration, mapped to the list of the type texts that its declarations gave (an anonymous one gets the tag `__enum_fixed_<salt>_<n>`). A host gives the enumeration and its constants that type. `enum e : 3;` in a struct body stays a bit-field.

- `Preprocessor.line_map` follows `#line` (the file name and the number of the directive) and a continued line: `Preprocessor.line_breaks` maps an output line index to the columns where a later source line begins, so a token after a backslash-newline gets its own source line. The output text does not change.
- A block-scope typedef that redeclares a name that an enclosing scope declares as a typedef (`typedef int T; ... { typedef long T; T v; }`) is renamed with the uses it governs (`_rename_block_scope_typedefs`), so the back ends see two types, and the parser no longer reports `unexpected token IDENT v`.
- A typedef name after `goto`, as a label (`s: ...` in a function body), and as the name of a struct tag followed by a declarator of the same name (`struct s s;`) parses.

- `Preprocessor.line_map`: the (file, line) of each line of the text that `preprocess()` returns. The output has no line markers, so a host needs the map to name the real source line of a diagnostic. The output text does not change.

- **`strict_allow` for strict mode.** `parse(..., strict_allow={"interrupt"})`
  lets one kind (`interrupt` or `fastcall`) pass, so a host can support one
  spelling and keep the others refused. A bare `interrupt` or `fastcall`
  before `*` is a marker only at the start of a declaration, so
  `interrupt * x` in an expression is a multiply. The strict scan covers
  header text, so shipped headers must not use refused markers.
- **Opt-in strict mode in `frontend.parse`.** `parse(..., strict_unsupported=True)`
  raises `UnsupportedConstructError` (`file:line: message`) for `__interrupt`,
  `_interrupt`, bare `interrupt`, `[[...interrupt...]]`,
  `__attribute__((interrupt))` and `__fastcall` / `_fastcall` / `fastcall`,
  where tolerant mode erases them silently. `unsupported_message` is a
  `str.format` template with `{name}`, so each host picks its own wording.
  Names that only contain the words, tags (`struct interrupt`) and string
  literals are not affected. The default is off; uc386 behaviour is unchanged.

### Fixed

- A macro parameter is no longer replaced inside a string literal or a character constant of the replacement list. `#define OUT(s) printf("%s", s)` with `OUT("x")` gave `printf("%"x"", "x")`. The replacement list is now split into preprocessing tokens (identifiers, numbers, literals with their `u8`/`u`/`U`/`L` prefix, punctuators, white space). A parameter is replaced only where the token is an identifier (C23 6.10.5). `#` stringizing escapes only the text inside a literal and collapses white space. `##` pastes tokens and also works in an object-like macro. `__VA_OPT__` is supported. Two tokens that were separate (`-` and `-1`, or `+` and `+` from an empty paste) stay separate. This holds at the end of a macro call too: `T(int)x` gives `int x`, not `intx`, and `ID(-)-1` gives `- -1`. An object-like macro that names itself through other tokens (`#define b (b+1)`, `#define AA BB+1` with `#define BB AA*2`) expands once. `#__VA_ARGS__` keeps one space where the source had white space (`"1, 2, 3"`). `__VA_OPT__` looks at the argument after its expansion. Two limits stay: the preprocessor expands text again until nothing changes, so a function-like macro name followed by a macro that expands to `(` is called (`G LP 2 RP`), and a host does not call `G`. A `, ## __VA_ARGS__` with an empty argument that is present drops the comma, as GCC does and clang does not. `tests/test_macro_tokens.py` compares the expansion with the host `cc -E`.
- `typeof(int (void))` (a function type name) parses: the retry rewrite makes `typeof(*(int (*)(void))0)`. A parenthesised abstract declarator such as `typeof(int (*)[3])` is still not handled. `tests/test_typeof_function_type.py`.
- **Nested constant folding does not cross constant widths.**
  `(u + 65535u) - 256ULL` became `u + 65279`, which skips the wrap of the
  `unsigned int` addition (`u = 4` gave 65283 instead of
  `0xffffffffffffff03`). `(x op c1) op c2` for `+`, `-` and `*` is folded
  only when c1 and c2 have the same width.

- **Copy propagation at level 3 follows the side effects of declaration
  initialisers and of the parts of an expression.** `int a = v; int b = a++;
  return a;` returned `v`. Each declarator now takes effect in order, so
  `int a = v, b = a++, c = a;` is right. The search for effects covers casts,
  subscripts, initialiser lists, `&&`, `||`, `?:`, statement expressions and
  member stores. A sequence point inside one expression (`(a++ > 0) && a`),
  and the condition of an `if`, kill the copy before the later reads.
- **A conditional store makes no copy.** `c && (x = y); return x;` read `x`
  as `y`. A branch of `if` no longer sees the copies of the other branch, and
  a label or a `case` clears the copies when the walk enters it.
- **Copies follow block scope.** `{ int i = ..; o = i; } return o;` returned a
  name that was out of scope. A declaration with no initialiser, and a block
  that hides an outer name, now kill the copies of that name. An initialiser
  of a `static` local is no copy.
- **Float detection is scoped to the function.** A float `x` in one
  function no longer stops `x * 8` becoming a shift on an integer `x` in
  another function (uc386 lost `shl` and `lea` that way).  A name declared
  in a function now takes its type from that function; other names take
  the file-scope declaration.
- **`(x << a) << b` and `(x >> a) >> b` are not merged when `a + b` is 16
  or more.**  The merge ignored the operand width, so
  `(y << 33) << 33` on a `long long` gave 4 and not 0.

- **The AST optimizer no longer applies integer-only rewrites to a float.**
  `x * 8` became `x << 3`, `x / 8u` became `x >> 3`, `(x * 3) * 5` folded
  to an integer constant that wraps in 16 bits, `x - x` and `x == x` folded
  to the int 0 and 1, `x * 0` and `0 / x` to the int 0, and `x + 0` to `x`.
  For a float or double `x` these gave wrong values (`float nv = 1.5f;
  nv * 4` was 1.5; uc386 converted the float to an integer, shifted and
  converted back). The optimizer knows no types, so the new
  `uc_core.floatness.FloatInfo` collects the names declared with a floating
  type (objects, functions, parameters, struct members; directly, through a
  typedef, as pointer or array, or with `typeof`). The rewrites above skip an
  operand that may be floating. A cast to a float type was never recognized
  (the cast target is a legacy `BasicType`, not `ast.BasicType`), so
  `(float)i * 8` was shifted too. Integer output of uc386 is unchanged.
- **`typeof(type-name)` parses.** The grammar takes only `typeof(expr)`, so
  `typeof(volatile unsigned char)`, `typeof(unsigned char *)` and
  `typeof(MyTypedef)` were parse errors. `frontend.parse` now rewrites the
  failing site to `typeof(*(type-name *)0)` and parses again (an array or
  function part gets its `(*)`: `typeof(int [3])` is `typeof(*(int (*)[3])0)`).
  Only a source that fails to parse and uses `typeof` pays for this.

- **The AST optimizer no longer removes, merges or repeats an access to a
  volatile object (C23 6.7.3).** It deleted adjacent stores to a volatile
  global, static, extern, local or typedef object (`g = 1; g = 2;`), a
  declaration initializer of a volatile object whose volatility came from
  a typedef or a pointer qualifier, and a store whose right side read a
  volatile object. It folded `v == v`, `v | v`, `(a | v) | v` and
  `v % 1`, turned `v * 2` into `v + v` (and, once guarded, into `v << 1`, which is
  wrong for a float; the multiply now stays), merged equal volatile reads
  through common subexpression elimination and copy propagation, and
  unrolled `for (volatile int i = 0; ...)`. The new module
  `uc_core.volatility` collects the names, typedefs, struct tags and
  struct members that are declared volatile (also through typedefs, pointer
  qualifiers and array element types); `ASTOptimizer.optimize` builds the
  table, and the optimizer keeps one test, `_touches_volatile`, for every
  rewrite that drops, repeats or merges an operand. `VolatileInfo` is
  public for other passes (uc80 uses it in its code generator). Code that
  mentions no volatile object is optimized as before. uc386 gets the fix
  with no change.

### Changed

- **`_fold_ternary` hook.** The constant-condition fold of `?:` is a method, so
  a back end can refuse the fold without its own walk of the operands. The
  walk of the operands now sits in one place with the sequence-point rules.

### Fixed (in the tree as 0.4.2 since 2026-10-24, not published then)

- **A label may precede an `asm(...)` statement.** `L: asm("nop");` was a
  parse error: the grammar (`c23.uplox` in uplox) took a label only before
  a statement or a declaration, and `asm` is an `asm_declaration` block
  item. C23 6.8.2 lets a label precede any statement. `c23.json` and
  `c23_parser.py` are regenerated from the changed grammar; the label node
  is a `LabelStmt` whose `stmt` is the `AsmDeclaration`. Found by the
  whetstone benchmark of uc80, whose timer macro is a label followed by
  an asm statement.

## 0.4.1 — 2026-08-20

Three fixes for cases where uc_core silently produced the wrong program
rather than an error: a DOS-qualifier strip that ate a struct tag, a
function-like macro invocation that was never expanded, and a lost
backslash in stringification. Plus `__has_include` / `#include_next`,
which libc++ headers gate their real includes on.

### Added

- **`__has_include` and `__has_include_next` in `#if` / `#elif`.** The
  operator was never implemented, and the condition evaluator's generic
  "unknown `IDENT(...)` becomes `0`" elision swallowed it silently — so
  `#if __has_include(<h>)` was always false. libc++'s `<ctime>` gates
  `#include <time.h>` on `__has_include(<time.h>)`, so the include was
  skipped even on hosts where the header existed and a direct
  `#include <time.h>` resolved fine; the failure surfaced later as
  missing declarations rather than as anything the preprocessor said.
  New `_expand_has_include` runs before macro expansion (the `<h>` /
  `"h"` header-name argument is not macro-expanded) and before the
  `IDENT(...)` elision, resolves the name the way `#include` would
  (angle-bracket names search the include-path list; quoted names also
  search the current file's directory) and substitutes `1` or `0`. The
  argument has to be a literal `<h>` or `"h"`: a header name that comes
  out of macro expansion, `__has_include(HEADER)`, still meets the
  `IDENT(...)` elision and reads false, and `__has_include` is not itself
  defined as a macro, so the common
  `#if defined(__has_include) && __has_include(<h>)` guard still takes
  its fallback branch.

- **`#include_next`.** The GCC/Clang extension: the header search starts
  *after* the directory holding the file that issued the directive, so a
  wrapper header can chain to the system one (libc++'s own `stddef.h`
  does `#include_next <stddef.h>`). `__has_include_next` honours the same
  skip. Implemented as `skip_current_dir=True` on `_process_include`,
  which prunes the search list up to and including the current file's
  directory.

### Changed

- **Include resolution is now shared between `#include` and
  `__has_include`.** The search loop moved out of `_process_include` into
  `Preprocessor._search_for_include` — exact match across the search
  paths first, then a case-insensitive scan so DOS-era sources that write
  `#include "global.h"` next to a real `GLOBAL.H` still resolve on
  case-sensitive hosts, with Windows-style backslashes in the name
  normalized to forward slashes. Both callers now agree on whether a
  header exists; what `#include` itself resolves to is unchanged. One
  diagnostic did move: a header that cannot be found is now named in the
  error as it was written, where 0.4.0 printed it after backslash
  normalization (`sys\stat.h`, not `sys/stat.h`).

- **The `uplox` dependency floor moves from `>=3.2.0` to `>=3.3.0`.** The
  generated parser bundle `src/uc_core/c23_parser.py` is unchanged in this
  release.

### Fixed

- **`near` / `far` / `huge` — and the other bare DOS qualifiers
  `cdecl`, `pascal`, `stdcall`, `fastcall`, `syscall`, `watcall`,
  `fortran` and `interrupt` — are no longer erased where they name a
  struct, union or enum tag.** uc_core strips the DOS-era qualifiers at
  the source level in `frontend.py` because the c23 grammar does not model
  them. The prefixed spellings (`__far`, `_huge`) are reserved, so erasing
  those is safe; the bare spellings are ordinary C identifiers — C23 has
  no `near`/`far`/`huge` — and a program is entitled to use the word. The
  lookahead already in `_DOS_QUALIFIER_RE` kept most uses safe (a name
  followed by `;`, `=` or `(` is never a qualifier, so `int huge;` and
  `huge = 1;` came through) but it cannot tell `struct huge mk` from
  `near int n`: both are the word followed by another word. Both halves
  of that were wrong. The loud one:

      struct huge { int a; };
      struct huge mk(void) { ... }

  became `struct mk(void) { ... }`, and uc80 reported
  `internal error: unexpected token 'KW_VOID'` against the line rather
  than the name — so it read as a compiler fault, not as a reserved word.
  The quiet one is worse: `struct huge v;` became `struct v;`, a
  well-formed forward declaration of a struct called `v`. Nothing was
  reported, the variable simply stopped existing, and the error landed
  later on whatever used it. A tag position is now matched first by the
  regex and put back verbatim by `_drop_dos_qualifier`. Only the word
  directly after `struct`/`union`/`enum` is treated as a tag, so
  `struct foo far *p` still loses its qualifier and `struct far far *p`
  keeps the tag and drops the qualifier — the DOS headers this pass
  exists for are unaffected.

  Still wrong: a typedef name. `typedef struct {...} huge; huge v;` has
  the same shape as `near int n`, with no keyword in front to
  disambiguate, and this pass has no typedef set to consult.

- **A function-like macro invocation whose `(` opens on the next line is
  now expanded.** [cpp.replace] puts no line constraint between a
  function-like macro's name and its `(` — only whitespace, and a newline
  is whitespace. Boost relies on it:

      BOOST_STATIC_CONSTANT
        (bool,
         value = ((sizeof(F) <= sizeof(function_buffer) && ...)));

  `_has_unclosed_macro_call` decides whether `preprocess()` glues the next
  source line on before expanding, and it was wrong in two independent
  ways, either of which alone loses the invocation. The paren scan skipped
  `' '` and `'\t'` but never `'\n'`; since the predicate is called per
  line, a macro name ending a line ran off the end and the call looked
  closed, so no continuation was ever merged. And once a line *had* been
  merged, the text reads `NAME\n   (args...`, where the name is again
  followed by `'\n'` — so the merge stopped after exactly one line and the
  invocation stayed unexpanded anyway. The skip class now includes `\n`
  and `\r`, and the predicate takes the next line, consulted only for the
  end-of-line case and only to confirm the continuation really opens with
  `(`: a bare function-like macro name at end of line is legal and is not
  an invocation, so merging unconditionally would swallow the following
  line, `#directive` and all. Both call sites are fixed — the top-level
  loop and the included-file path.

  An unexpanded invocation is not a diagnostic; it is a declaration that
  vanishes. In the ucpp386 Boost.Test build, `BOOST_STATIC_CONSTANT`
  survived unexpanded exactly once in a 4.7 MB translation unit, so the
  `value` member of
  `boost::detail::function::function_allows_small_object_optimization`
  was never declared at all. Nothing in the preprocessor's own output
  looked wrong. The Boost.Test crash first blamed on that missing member
  was afterwards traced to a separate ucpp386 fault, an unevaluable
  `alignment_of`, so what this fix removes is a silently lost
  declaration, not that crash.

- **Stringification no longer drops a backslash.**
  `_handle_stringification` passed the already-quoted argument as
  `re.sub`'s replacement string, and `re.sub` interprets backslash
  sequences there (`\1`, `\\`, …) — so the doubled backslashes the
  stringifier had just written were collapsed back to single ones.
  `EXPECT_EQ("'\"' (34, 0x22)", x)` expanded to
  `Compare("\"'\\"' (34, 0x22)\"", …)`, one `\` short before the inner
  quote, leaving an unbalanced string literal and a lexical error further
  down the pipeline. The replacement is now passed as a lambda so the text
  reaches the output verbatim.

### Documentation

- **README "Related Projects" rewritten in Simplified Technical
  English** (ASD-STE100 Issue 9): gerund heads and "via" removed,
  articles restored, semicolons replaced, and one canonical name per
  project across the sibling repos (rules 1.11 and 9.4). File names and
  test results are unchanged, and no other part of the README changed.
  The entries are not word-for-word fact-preserving: uc80 now reads as a
  C compiler rather than a C23 one, which matches its own README, and
  several entries gained a detail the old one-liners left out.

### Test surface

`tests/test_dos_tolerance.py` gains 17 cases across five functions, all
for the tag-position fix: tag declarations and references for
`struct`/`union`/`enum`, a tag through a pointer, a tag as a parameter,
`cdecl` and `interrupt` as tags, a check that the tag keeps its *name*
(so a later `struct huge` reference still resolves), a check that
`struct huge v;` still declares `v` rather than parsing as a forward
declaration, and the two mixed cases `struct foo far *p` and
`struct far far *p`.

The three preprocessor changes ship without tests in this repo; they were
found and verified downstream, in the ucpp386 Boost.Test build.

---

Earlier history predates this file — see the git log for anything before
0.4.0.

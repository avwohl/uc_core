"""Find references, calls and opaque uses across the translation unit."""

import re
from dataclasses import dataclass, field
from . import ast, _dcfast
from .volatility import children as _children

_TOKEN = re.compile(r"[A-Za-z_@$.?][A-Za-z0-9_@$.?]*")


@dataclass
class ProgramScan:
    value_refs: set = field(default_factory=set)   # named other than called
    call_args: dict = field(default_factory=dict)  # name -> {argument counts}
    asm_funcs: set = field(default_factory=set)    # functions with asm in them
    asm_tokens: set = field(default_factory=set)   # lower-case asm tokens
    body_names: dict = field(default_factory=dict) # function -> names used


def _ident(node) -> str:
    n = node.name
    return n.text if hasattr(n, "text") else str(n)


def scan_program(unit, name_of) -> ProgramScan:
    """One walk over the whole translation unit."""
    scan = ProgramScan()
    for item in unit.items or []:
        cur = None
        if isinstance(item, ast.FunctionDef):
            cur = name_of(item)
            if cur is not None:
                scan.body_names.setdefault(cur, set())
        stack = [item]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if not _dcfast.is_dataclass(node) or isinstance(node, type):
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, ast.Identifier):
                nm = _ident(node)
                scan.value_refs.add(nm)
                if cur is not None:
                    scan.body_names[cur].add(nm)
                continue
            if isinstance(node, (ast.Call, ast.CallNoArgs)):
                fn = node.func
                args = getattr(node, "args", None) or []
                if isinstance(fn, ast.Identifier):
                    nm = _ident(fn)
                    scan.call_args.setdefault(nm, set()).add(len(args))
                    if cur is not None:
                        scan.body_names[cur].add(nm)
                    stack.extend(a for a in args)
                    continue
            if isinstance(node, (ast.AsmDeclaration, ast.AsmStmt)):
                tmpl = getattr(node, "template", None) or []
                text = "".join(getattr(getattr(s, "value", None), "text", "")
                               for s in tmpl)
                scan.asm_tokens.update(t.lower() for t in _TOKEN.findall(text))
                if cur is not None:
                    scan.asm_funcs.add(cur)
            stack.extend(_children(node))
    return scan

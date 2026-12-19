"""Helpers for C syntax trees before target instruction selection."""

import dataclasses
from typing import Callable
from . import ast, ast_legacy as lt, _dcfast
from ._const import int_value, make_int_lit
from .volatility import children as _children


def _is_node(x) -> bool:
    return (dataclasses.is_dataclass(x) and not isinstance(x, type)
            and type(x).__module__ != lt.__name__)


def _fields(node) -> tuple:
    cls = type(node)
    names = _FIELD_CACHE.get(cls)
    if names is None:
        names = tuple(f.name for f in dataclasses.fields(node)
                      if f.name not in ("pos", "location"))
        _FIELD_CACHE[cls] = names
    return names


_FIELD_CACHE: dict = {}


def _tok(text: str, kind: str = "IDENT"):
    from uc_core.c23_parser import Token
    return Token(name=kind, text=text, line=0, column=0, offset=0, file_id=0)


def _ident(name: str):
    return ast.Identifier(name=_tok(name))


def _int(k: int):
    if k < 0:
        return ast.UnaryOp(op="-", operand=make_int_lit(-k))
    return make_int_lit(k)


def _op(node):
    op = getattr(node, "op", None)
    return getattr(op, "text", op)


def _identifier(node):
    return node.name.text if isinstance(node, ast.Identifier) else None


def _integer(node):
    return int_value(node) if isinstance(node, ast.IntLiteral) else None


def _binary(node, op):
    return isinstance(node, ast.BinaryOp) and _op(node) == op


def _body(node):
    return node.items if isinstance(node, ast.CompoundStmt) else [node]


def _expression(node):
    if isinstance(node, ast.ExpressionStmt):
        return node.expr
    return node


def address_taken_names(body, *, taint_all=False) -> set:
    """Find local objects whose addresses can escape."""
    out: set = set()
    stack = [body]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.UnaryOp):
            op = getattr(node.op, "text", node.op)
            if op == "&" and not getattr(node, "_acse", False):
                sub = [node.operand]
                while sub:
                    x = sub.pop()
                    if isinstance(x, ast.Identifier):
                        out.add(x.name.text)
                    elif taint_all:
                        if (_dcfast.is_dataclass(x)
                                and not isinstance(x, type)):
                            sub.extend(_children(x))
                    elif isinstance(x, ast.Member):
                        sub.append(x.obj)
                    elif isinstance(x, (ast.Index, ast.ArrowMember)):
                        pass
                    elif (isinstance(x, ast.UnaryOp)
                          and getattr(x.op, "text", x.op) == "*"):
                        pass
                    elif _dcfast.is_dataclass(x) and not isinstance(x, type):
                        sub.extend(_children(x))
        if _dcfast.is_dataclass(node) and not isinstance(node, type):
            stack.extend(_children(node))
    return out


ASSIGN_OPS = frozenset(("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="))


@dataclasses.dataclass(frozen=True)
class PassTypes:
    """Target services for passes that need the scoped C type environment."""

    legacy: Callable
    resolved: Callable
    symbol: Callable
    resolve: Callable
    variables: Callable

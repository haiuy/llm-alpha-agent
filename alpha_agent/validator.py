"""Static checks for BRAIN FASTEXPR alpha expressions.

Catching mistakes before simulation saves simulation budget and gives the LLM precise,
actionable error messages (self-repair) instead of a generic "simulation failed".

Checks:
  * syntax (statements separated by ';', local assignments, infix ops, ternary, kwargs)
  * unknown operators / unknown identifiers (hallucinated data fields)
  * VECTOR fields must be wrapped by a vector operator (vec_*)
  * complexity limits: distinct data fields and operator count
  * arity, from the operator's `definition` string (warnings only)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

# --------------------------------------------------------------------------- tokenizer

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<str>"[^"]*"|'[^']*')
  | (?P<name>[A-Za-z_][A-Za-z0-9_\.]*)
  | (?P<op>&&|\|\||<=|>=|==|!=|[-+*/^<>!?:(),;=])
    """,
    re.VERBOSE,
)


class ExprSyntaxError(ValueError):
    pass


@dataclass
class Tok:
    kind: str
    text: str
    pos: int


def tokenize(src: str) -> list[Tok]:
    toks, i = [], 0
    while i < len(src):
        m = _TOKEN_RE.match(src, i)
        if not m:
            raise ExprSyntaxError(f"unexpected character {src[i]!r} at position {i}")
        kind = m.lastgroup
        if kind != "ws":
            toks.append(Tok(kind, m.group(), i))
        i = m.end()
    toks.append(Tok("eof", "", len(src)))
    return toks


# --------------------------------------------------------------------------- AST


@dataclass
class Num:
    value: str


@dataclass
class Str:
    value: str


@dataclass
class Name:
    id: str


@dataclass
class Call:
    func: str
    args: list["Node"]
    kwargs: dict[str, "Node"]


@dataclass
class BinOp:
    op: str
    left: "Node"
    right: "Node"


@dataclass
class Unary:
    op: str
    operand: "Node"


@dataclass
class Ternary:
    cond: "Node"
    then: "Node"
    other: "Node"


@dataclass
class Assign:
    target: str
    value: "Node"


Node = Union[Num, Str, Name, Call, BinOp, Unary, Ternary, Assign]

_BINARY_LEVELS = [
    ("||",),
    ("&&",),
    ("<", ">", "<=", ">=", "==", "!="),
    ("+", "-"),
    ("*", "/"),
    ("^",),
]


class _Parser:
    def __init__(self, toks: list[Tok]):
        self.toks, self.i = toks, 0

    @property
    def cur(self) -> Tok:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def eat(self, text: Optional[str] = None, kind: Optional[str] = None) -> Tok:
        t = self.cur
        if (text is not None and t.text != text) or (kind is not None and t.kind != kind):
            want = text or kind
            got = t.text or "end of expression"
            raise ExprSyntaxError(f"expected {want!r} but found {got!r} at position {t.pos}")
        self.i += 1
        return t

    def program(self) -> list[Node]:
        stmts = []
        while self.cur.kind != "eof":
            if self.cur.text == ";":
                self.eat(";")
                continue
            if self.cur.kind == "name" and self.peek().text == "=":
                target = self.eat(kind="name").text
                self.eat("=")
                stmts.append(Assign(target, self.expr()))
            else:
                stmts.append(self.expr())
            if self.cur.kind != "eof":
                self.eat(";")
        if not stmts:
            raise ExprSyntaxError("empty expression")
        return stmts

    def expr(self) -> Node:
        cond = self.binary(0)
        if self.cur.text == "?":
            self.eat("?")
            then = self.expr()
            self.eat(":")
            return Ternary(cond, then, self.expr())
        return cond

    def binary(self, level: int) -> Node:
        if level == len(_BINARY_LEVELS):
            return self.unary()
        node = self.binary(level + 1)
        while self.cur.kind == "op" and self.cur.text in _BINARY_LEVELS[level]:
            op = self.eat().text
            node = BinOp(op, node, self.binary(level + 1))
        return node

    def unary(self) -> Node:
        if self.cur.text in ("-", "+", "!"):
            op = self.eat().text
            return Unary(op, self.unary())
        return self.primary()

    def primary(self) -> Node:
        t = self.cur
        if t.kind == "num":
            self.i += 1
            return Num(t.text)
        if t.kind == "str":
            self.i += 1
            return Str(t.text[1:-1])
        if t.text == "(":
            self.eat("(")
            node = self.expr()
            self.eat(")")
            return node
        if t.kind == "name":
            self.i += 1
            if self.cur.text == "(":
                return self.call(t.text)
            return Name(t.text)
        raise ExprSyntaxError(f"unexpected {t.text or 'end of expression'!r} at position {t.pos}")

    def call(self, func: str) -> Call:
        self.eat("(")
        args, kwargs = [], {}
        if self.cur.text != ")":
            while True:
                if self.cur.kind == "name" and self.peek().text == "=":
                    key = self.eat(kind="name").text
                    self.eat("=")
                    kwargs[key] = self.expr()
                else:
                    if kwargs:
                        raise ExprSyntaxError(f"positional argument after keyword argument in {func}()")
                    args.append(self.expr())
                if self.cur.text == ",":
                    self.eat(",")
                    continue
                break
        self.eat(")")
        return Call(func, args, kwargs)


def parse(src: str) -> list[Node]:
    return _Parser(tokenize(src)).program()


# --------------------------------------------------------------------------- operator specs


@dataclass
class OperatorSpec:
    name: str
    category: str = ""
    definition: str = ""
    description: str = ""
    n_required: Optional[int] = None
    n_total: Optional[int] = None
    kw_names: set[str] = field(default_factory=set)
    variadic: bool = False

    @classmethod
    def from_definition(cls, name: str, category: str = "", definition: str = "", description: str = "") -> "OperatorSpec":
        spec = cls(name=name, category=category or "", definition=definition or "", description=description or "")
        m = re.search(re.escape(name) + r"\s*\(", spec.definition)
        if not m:
            return spec
        depth, start, end = 1, m.end(), None
        for j in range(m.end(), len(spec.definition)):
            ch = spec.definition[j]
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0:
                end = j
                break
        if end is None:
            return spec
        params = [p.strip() for p in _split_top(spec.definition[start:end]) if p.strip()]
        required = 0
        for p in params:
            if p in ("..", "...", "…") or p.endswith(".."):
                spec.variadic = True
            elif "=" in p:
                spec.kw_names.add(p.split("=")[0].strip())
            else:
                required += 1
        spec.n_required, spec.n_total = required, required + len(spec.kw_names)
        return spec

    @property
    def is_vector(self) -> bool:
        return self.category.lower() == "vector" or self.name.startswith("vec_")


def _split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


# --------------------------------------------------------------------------- validation

GROUP_FIELDS = {"market", "sector", "industry", "subindustry", "country", "exchange", "currency"}
BASE_FIELDS = {"open", "high", "low", "close", "volume", "vwap", "cap", "returns", "adv20", "sharesout"}
CONSTANTS = {"true", "false", "nan", "NaN", "inf", "Inf"}
_INFIX = {
    "+": "add", "-": "subtract", "*": "multiply", "/": "divide", "^": "power",
    "<": "less", ">": "greater", "<=": "less_equal", ">=": "greater_equal",
    "==": "equal", "!=": "not_equal", "&&": "and", "||": "or",
}


@dataclass
class ValidationResult:
    expression: str
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    operators: list[str] = field(default_factory=list)
    n_operators: int = 0

    @property
    def normalized(self) -> str:
        return normalize(self.expression)

    def to_dict(self) -> dict:
        return {
            "expression": self.expression,
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "fields": self.fields,
            "operators": self.operators,
            "n_operators": self.n_operators,
        }


def normalize(expr: str) -> str:
    """Whitespace-insensitive key used for de-duplication."""
    return re.sub(r"\s+", "", expr).rstrip(";")


class ExpressionValidator:
    def __init__(
        self,
        operators: Iterable[OperatorSpec],
        field_types: dict[str, str],
        max_fields: int = 4,
        max_operators: int = 8,
        extra_fields: Iterable[str] = BASE_FIELDS,
        group_fields: Iterable[str] = GROUP_FIELDS,
    ):
        self.ops = {o.name: o for o in operators}
        # field id -> "MATRIX" | "VECTOR" | "GROUP" | ...
        self.field_types = {k: (v or "MATRIX").upper() for k, v in field_types.items()}
        for f in extra_fields:
            self.field_types.setdefault(f, "MATRIX")
        for g in group_fields:
            self.field_types.setdefault(g, "GROUP")
        self.max_fields = max_fields
        self.max_operators = max_operators

    def validate(self, expression: str) -> ValidationResult:
        res = ValidationResult(expression=expression, ok=False)
        try:
            stmts = parse(expression)
        except ExprSyntaxError as e:
            res.errors.append(f"syntax error: {e}")
            return res

        local_vars: set[str] = set()
        used_fields: list[str] = []
        used_ops: list[str] = []

        def visit(node: Node, vector_ctx: bool) -> None:
            if isinstance(node, Assign):
                visit(node.value, vector_ctx)
                local_vars.add(node.target)
            elif isinstance(node, Name):
                self._check_name(node.id, vector_ctx, local_vars, res, used_fields)
            elif isinstance(node, Call):
                used_ops.append(node.func)
                spec = self.ops.get(node.func)
                if self.ops and spec is None:
                    res.errors.append(f"unknown operator '{node.func}'" + _suggest(node.func, self.ops))
                if spec is not None:
                    self._check_arity(node, spec, res)
                inner_vec = bool(spec and spec.is_vector) or node.func.startswith("vec_")
                for a in node.args:
                    visit(a, inner_vec)
                for v in node.kwargs.values():
                    visit(v, inner_vec)
            elif isinstance(node, BinOp):
                used_ops.append(_INFIX.get(node.op, node.op))
                visit(node.left, False)
                visit(node.right, False)
            elif isinstance(node, Unary):
                visit(node.operand, vector_ctx)
            elif isinstance(node, Ternary):
                used_ops.append("if_else")
                for n in (node.cond, node.then, node.other):
                    visit(n, False)

        for s in stmts:
            visit(s, False)

        data_fields = [f for f in dict.fromkeys(used_fields) if self.field_types.get(f) != "GROUP"]
        res.fields = data_fields
        res.operators = list(dict.fromkeys(used_ops))
        res.n_operators = len(used_ops)
        if len(data_fields) > self.max_fields:
            res.errors.append(f"too many data fields ({len(data_fields)} > {self.max_fields}): {data_fields}")
        if len(used_ops) > self.max_operators:
            res.errors.append(f"too many operators ({len(used_ops)} > {self.max_operators}); simplify the expression")
        if isinstance(stmts[-1], Assign):
            res.errors.append("the last statement must be an expression, not an assignment")
        res.ok = not res.errors
        return res

    def _check_name(self, name, vector_ctx, local_vars, res, used_fields) -> None:
        if name in local_vars or name in CONSTANTS:
            return
        ftype = self.field_types.get(name)
        if ftype is None:
            if self.field_types:
                res.errors.append(f"unknown data field '{name}'" + _suggest(name, self.field_types))
            return
        used_fields.append(name)
        if ftype == "VECTOR" and not vector_ctx:
            res.errors.append(
                f"'{name}' is a VECTOR field; wrap it in a vector operator first, e.g. vec_avg({name})"
            )

    @staticmethod
    def _check_arity(node: Call, spec: OperatorSpec, res: ValidationResult) -> None:
        if spec.n_required is None:
            return
        n_pos = len(node.args)
        if n_pos < spec.n_required and not node.kwargs:
            res.warnings.append(
                f"{spec.name}() got {n_pos} positional args, definition is `{spec.definition}`"
            )
        elif not spec.variadic and n_pos > spec.n_total:
            res.warnings.append(
                f"{spec.name}() got {n_pos} positional args, definition is `{spec.definition}`"
            )
        unknown_kw = set(node.kwargs) - spec.kw_names
        if spec.kw_names and unknown_kw:
            res.warnings.append(f"{spec.name}() unknown keyword(s) {sorted(unknown_kw)}; definition `{spec.definition}`")


def _suggest(name: str, candidates: Iterable[str]) -> str:
    import difflib

    close = difflib.get_close_matches(name, list(candidates), n=3, cutoff=0.75)
    return f" (did you mean {', '.join(close)}?)" if close else ""

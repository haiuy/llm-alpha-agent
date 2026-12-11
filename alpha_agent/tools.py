"""Tools exposed to the LLM, plus the shared run context they read and write."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from .brain import BrainBackend, SimRequest, SimResult
from .config import RunConfig
from .validator import ExpressionValidator, OperatorSpec, normalize

# --------------------------------------------------------------------------- retrieval


class FieldRetriever:
    """Keyword (BM25-style) search over data-field ids and descriptions.

    Kept behind a small interface so it can be swapped for an embedding / vector-DB
    retriever without touching the agent.
    """

    def __init__(self, fields: pd.DataFrame):
        self.df = fields.reset_index(drop=True).copy()
        self.df["description"] = self.df["description"].fillna("").astype(str)
        self.docs = [_tokens(f"{i} {d}") for i, d in zip(self.df["id"], self.df["description"])]
        self.df_count = Counter(t for doc in self.docs for t in set(doc))
        self.avg_len = sum(map(len, self.docs)) / max(len(self.docs), 1)

    def search(self, query: str, k: int = 15, mask: Optional[pd.Series] = None) -> pd.DataFrame:
        q = _tokens(query)
        n = len(self.docs)
        scores = []
        for doc in self.docs:
            tf, s = Counter(doc), 0.0
            for t in q:
                if t in tf:
                    idf = math.log(1 + (n - self.df_count[t] + 0.5) / (self.df_count[t] + 0.5))
                    s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(doc) / self.avg_len))
            scores.append(s)
        out = self.df.assign(score=scores)
        if mask is not None:
            out = out[mask.values]
        if q:
            out = out[out["score"] > 0]
        return out.sort_values(["score", "alphaCount"], ascending=[False, True]).head(k)


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1]


# --------------------------------------------------------------------------- run context


@dataclass
class Candidate:
    expression: str
    rationale: str
    result: SimResult


@dataclass
class RunContext:
    cfg: RunConfig
    backend: BrainBackend
    validator: ExpressionValidator
    operators: dict[str, OperatorSpec]
    fields: pd.DataFrame
    retriever: FieldRetriever
    history: list[Candidate] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    counters: Counter = field(default_factory=Counter)
    finished: bool = False
    final_summary: str = ""

    @classmethod
    def build(cls, cfg: RunConfig, backend: BrainBackend) -> "RunContext":
        ops = backend.operators()
        fields = backend.datafields()
        validator = ExpressionValidator(
            ops,
            dict(zip(fields["id"], fields["type"])),
            max_fields=cfg.agent.max_fields_per_alpha,
            max_operators=cfg.agent.max_operators_per_alpha,
        )
        return cls(cfg, backend, validator, {o.name: o for o in ops}, fields, FieldRetriever(fields))

    @property
    def sims_used(self) -> int:
        return self.counters["simulated"]

    @property
    def budget_left(self) -> int:
        return max(0, self.cfg.agent.simulation_budget - self.sims_used)

    def coverage_warnings(self, fields: list[str]) -> list[str]:
        cov = dict(zip(self.fields["id"], self.fields.get("coverage", pd.Series(dtype=float))))
        out = []
        for f in fields:
            c = cov.get(f)
            if c is not None and not pd.isna(c) and c < self.cfg.brain.min_coverage:
                out.append(f"'{f}' coverage is {c:.0%}: likely CONCENTRATED_WEIGHT failure; prefer fields with coverage >= {self.cfg.brain.min_coverage:.0%}")
        return out


# --------------------------------------------------------------------------- tool plumbing


class Tool:
    def __init__(self, name: str, description: str, args_model: type[BaseModel], fn: Callable[[RunContext, BaseModel], str]):
        self.name, self.description, self.args_model, self.fn = name, description, args_model, fn

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": _inline_refs(self.args_model.model_json_schema())},
        }

    def __call__(self, ctx: RunContext, raw_args: str) -> str:
        try:
            args = self.args_model.model_validate(json.loads(raw_args or "{}"))
        except (json.JSONDecodeError, ValidationError) as e:
            return f"ERROR: invalid arguments for {self.name}: {e}"
        try:
            return self.fn(ctx, args)
        except Exception as e:  # surface tool failures to the model instead of crashing the run
            return f"ERROR: {self.name} failed: {type(e).__name__}: {e}"


def _inline_refs(schema: dict) -> dict:
    """Resolve $defs/$ref so providers with partial JSON-schema support accept the tool."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


# --------------------------------------------------------------------------- tool implementations


class SearchFieldsArgs(BaseModel):
    query: str = Field(description="Keywords describing the data you need, e.g. 'free cash flow yield' or 'analyst revision'")
    k: int = Field(15, ge=1, le=40, description="Number of fields to return")
    data_type: Optional[Literal["MATRIX", "VECTOR"]] = Field(None, description="Restrict to one field type")


def search_datafields(ctx: RunContext, a: SearchFieldsArgs) -> str:
    df = ctx.fields
    mask = pd.Series(True, index=df.index)
    if "coverage" in df:
        mask &= df["coverage"].fillna(0) >= ctx.cfg.brain.min_coverage
    if a.data_type and "type" in df:
        mask &= df["type"] == a.data_type
    hits = ctx.retriever.search(a.query, a.k, mask=mask)
    ctx.counters["field_searches"] += 1
    if hits.empty:
        return f"No fields with coverage >= {ctx.cfg.brain.min_coverage:.0%} match '{a.query}'. Try broader or different keywords."
    cols = [c for c in ["id", "type", "coverage", "alphaCount", "description"] if c in hits]
    hits = hits[cols].copy()
    hits["description"] = hits["description"].str.slice(0, 110)
    return hits.to_markdown(index=False)


class OperatorDocsArgs(BaseModel):
    names: list[str] = Field(description="Operator names to look up, e.g. ['ts_regression', 'group_neutralize']", max_length=15)


def get_operator_docs(ctx: RunContext, a: OperatorDocsArgs) -> str:
    lines = []
    for n in a.names:
        op = ctx.operators.get(n)
        if op is None:
            from .validator import _suggest

            lines.append(f"- {n}: NOT AVAILABLE{_suggest(n, ctx.operators)}")
        else:
            lines.append(f"- {op.definition or op.name}  [{op.category}]: {' '.join(op.description.split())[:300]}")
    return "\n".join(lines)


class ValidateArgs(BaseModel):
    expression: str = Field(description="FASTEXPR alpha expression")


def validate_expression(ctx: RunContext, a: ValidateArgs) -> str:
    ctx.counters["validations"] += 1
    res = ctx.validator.validate(a.expression)
    d = res.to_dict()
    d["warnings"] += ctx.coverage_warnings(res.fields)
    return json.dumps(d)


class AlphaCandidate(BaseModel):
    expression: str = Field(description="FASTEXPR alpha expression")
    rationale: str = Field(description="Specific economic rationale: what inefficiency/behaviour it exploits and why the sign is right")
    neutralization: Optional[str] = Field(None, description="Override neutralization, e.g. INDUSTRY or SUBINDUSTRY")
    decay: Optional[int] = Field(None, ge=0, le=30, description="Override linear decay (days)")
    truncation: Optional[float] = Field(None, ge=0.01, le=0.2, description="Override max weight per stock")


class SimulateArgs(BaseModel):
    alphas: list[AlphaCandidate] = Field(description="Alphas to backtest in one batch", min_length=1)


def simulate_alphas(ctx: RunContext, a: SimulateArgs) -> str:
    ag, base = ctx.cfg.agent, ctx.cfg.brain.settings
    header, to_run = [], []
    per_item: dict[int, list[str]] = {}  # output lines keyed by the alpha's position in the batch
    batch = a.alphas[: ag.max_batch]
    if len(a.alphas) > ag.max_batch:
        header.append(f"NOTE: only the first {ag.max_batch} alphas were considered (max batch size).")
    for i, c in enumerate(batch, 1):
        ctx.counters["proposed"] += 1
        res = ctx.validator.validate(c.expression)
        if not res.ok:
            ctx.counters["rejected_by_validator"] += 1
            per_item[i] = [f"[{i}] REJECTED (not simulated, no budget used) `{c.expression}` -> {'; '.join(res.errors)}"]
            continue
        if c.neutralization and c.neutralization not in ctx.cfg.brain.allowed_neutralizations:
            per_item[i] = [f"[{i}] REJECTED: neutralization must be one of {ctx.cfg.brain.allowed_neutralizations}"]
            continue
        settings = base.model_copy(update={k: v for k, v in c.model_dump(include={"neutralization", "decay", "truncation"}).items() if v is not None})
        key = f"{res.normalized}|{settings.neutralization}|{settings.decay}|{settings.truncation}"
        if key in ctx.seen:
            ctx.counters["duplicates"] += 1
            per_item[i] = [f"[{i}] DUPLICATE of an earlier simulation, skipped: `{c.expression}`"]
            continue
        if len(to_run) >= ctx.budget_left:
            per_item[i] = [f"[{i}] SKIPPED: simulation budget exhausted `{c.expression}`"]
            continue
        ctx.seen.add(key)
        to_run.append((i, c, settings, ctx.coverage_warnings(res.fields)))

    if to_run:
        t0 = time.perf_counter()
        results = ctx.backend.simulate([SimRequest(c.expression, s) for _, c, s, _ in to_run])
        ctx.counters["simulation_seconds"] += int(time.perf_counter() - t0)
        for (i, c, s, warns), r in zip(to_run, results):
            ctx.counters["simulated"] += 1
            ctx.history.append(Candidate(c.expression, c.rationale, r))
            per_item[i] = [f"[{i}] " + _format_result(r, s, base, ag.target_sharpe, ag.target_fitness, ctx)]
            per_item[i] += [f"     warning: {w}" for w in warns]
    lines = header + [line for i in sorted(per_item) for line in per_item[i]]
    lines.append(f"Simulation budget left: {ctx.budget_left}/{ag.simulation_budget}.")
    return "\n".join(lines)


def _format_result(r: SimResult, s, base, tgt_sharpe, tgt_fit, ctx: RunContext) -> str:
    diff = {k: v for k, v in s.model_dump().items() if v != getattr(base, k)}
    tag = f" settings={diff}" if diff else ""
    if r.status != "ok":
        ctx.counters["simulation_errors"] += 1
        return f"ERROR `{r.expression}`{tag} -> {r.error}"
    m = r.metrics
    failed = r.failed_checks
    sharpe, fit = m.get("sharpe") or 0, m.get("fitness") or 0
    if not failed:
        verdict = "PASS"
        ctx.counters["passed"] += 1
    elif sharpe <= -0.5 * tgt_sharpe:
        verdict = "WRONG SIGN? (negative sharpe; consider negating)"
    elif sharpe >= 0.7 * tgt_sharpe or fit >= 0.7 * tgt_fit:
        verdict = "NEAR (worth refining)"
    else:
        verdict = "FAIL"
    return (
        f"{verdict} id={r.alpha_id} `{r.expression}`{tag} sharpe={m.get('sharpe')} fitness={m.get('fitness')} "
        f"turnover={m.get('turnover')} long/short={m.get('long_count')}/{m.get('short_count')} failed={failed or 'none'}"
    )


class BestArgs(BaseModel):
    k: int = Field(8, ge=1, le=25)
    sort_by: Literal["fitness", "sharpe", "abs_sharpe"] = "fitness"


def get_best_results(ctx: RunContext, a: BestArgs) -> str:
    rows = []
    for c in ctx.history:
        if c.result.status != "ok":
            continue
        m = c.result.metrics
        rows.append({
            "alpha_id": c.result.alpha_id, "expression": c.expression,
            "neut": c.result.settings.get("neutralization"), "decay": c.result.settings.get("decay"),
            "sharpe": m.get("sharpe"), "fitness": m.get("fitness"), "turnover": m.get("turnover"),
            "failed": ",".join(c.result.failed_checks) or "-",
        })
    if not rows:
        return "No successful simulations yet."
    df = pd.DataFrame(rows)
    key = df["sharpe"].abs() if a.sort_by == "abs_sharpe" else df[a.sort_by]
    df = df.assign(_k=key).sort_values("_k", ascending=False).drop(columns="_k").head(a.k)
    return df.to_markdown(index=False)


class FinishArgs(BaseModel):
    summary: str = Field(description="What was tried, what worked, and which alpha ids are worth submitting")


def finish(ctx: RunContext, a: FinishArgs) -> str:
    ctx.finished = True
    ctx.final_summary = a.summary
    return "Run finished."


TOOLS: list[Tool] = [
    Tool("search_datafields",
         "Search the available data fields (already filtered to the configured datasets and minimum coverage). "
         "Returns id, type (MATRIX/VECTOR), coverage, alphaCount (crowding) and description.",
         SearchFieldsArgs, search_datafields),
    Tool("get_operator_docs", "Get the exact signature and description of operators before using them.",
         OperatorDocsArgs, get_operator_docs),
    Tool("validate_expression",
         "Statically check an expression (syntax, unknown operators/fields, VECTOR handling, complexity limits). Free: uses no simulation budget.",
         ValidateArgs, validate_expression),
    Tool("simulate_alphas",
         "Backtest a batch of alphas on BRAIN and get sharpe, fitness, turnover and failed submission checks. "
         "Uses simulation budget; invalid or duplicate expressions are rejected for free.",
         SimulateArgs, simulate_alphas),
    Tool("get_best_results", "Show the best alphas simulated so far in this run.", BestArgs, get_best_results),
    Tool("finish", "End the run with a summary. Call when the budget is used up or no promising direction is left.",
         FinishArgs, finish),
]
TOOL_MAP = {t.name: t for t in TOOLS}

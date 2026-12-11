"""Prompt construction. Kept separate so prompt versions can be compared in evals."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import pandas as pd

from .tools import RunContext

PROMPT_VERSION = "agent-v1"

SYSTEM_TEMPLATE = """You are a quantitative researcher building alphas on the WorldQuant BRAIN platform.
You work autonomously through tools. Your goal: turn the research hypothesis into alphas that PASS
all submission checks (sharpe >= {target_sharpe}, fitness >= {target_fitness}, turnover 1%-70%,
weight not concentrated), each with a specific economic rationale.

## Workflow
1. Explore: use search_datafields to find fields relevant to the hypothesis. Prefer good coverage and
   moderate alphaCount (very high alphaCount = crowded signal).
2. Check syntax: use get_operator_docs for any operator you are not 100% sure about.
3. Draft several diverse candidates and simulate them in batches of up to {max_batch} with simulate_alphas.
   validate_expression is free; simulations are limited to {budget} in total.
4. Analyse every result. Typical fixes:
   - "WRONG SIGN?" -> negate the expression (and fix the rationale).
   - "NEAR" -> refine: group_neutralize / group_rank by industry or subindustry, a different window,
     ts_decay_linear or a higher decay for high turnover, winsorize/rank for outliers, combine two related ideas.
   - CONCENTRATED_WEIGHT -> the field has low coverage: use ts_backfill / group_backfill or another field.
   - errors -> read the message, fix the expression.
   Spend roughly half of the budget refining the best candidates rather than only trying new ideas.
5. Call finish with a summary when the budget is exhausted or no promising direction remains.

## Rules
- Use only operators listed below and only fields returned by search_datafields (plus: {base_fields};
  group fields for group operators: {group_fields}).
- VECTOR fields must go through a vector operator first, e.g. vec_avg(field).
- Fundamental fields update rarely: wrap them in ts_backfill(field, 10) or similar.
- At most {max_fields} data fields and {max_ops} operators per alpha. No short-term price reversal components.
- Default settings: region={region}, universe={universe}, delay={delay}, neutralization={neutralization},
  decay={decay}, truncation={truncation}. You may override neutralization ({neuts}), decay and truncation per alpha.
- Rationales must be specific to the expression (what is measured, why it predicts returns, why this sign).

## Available operators (call get_operator_docs for signatures)
{operator_list}

## Data available
{data_summary}
"""


def operator_list(ctx: RunContext) -> str:
    by_cat = defaultdict(list)
    for op in ctx.operators.values():
        by_cat[op.category or "Other"].append(op.name)
    return "\n".join(f"- {cat}: {', '.join(sorted(names))}" for cat, names in sorted(by_cat.items()))


def data_summary(ctx: RunContext) -> str:
    df = ctx.fields
    if df.empty:
        return "No data fields loaded."
    cov_ok = (df["coverage"].fillna(0) >= ctx.cfg.brain.min_coverage) if "coverage" in df else pd.Series(True, index=df.index)
    parts = []
    group_col = "dataset_id" if "dataset_id" in df else None
    groups = df.groupby(group_col) if group_col else [("all", df)]
    for ds, g in groups:
        types = g["type"].value_counts().to_dict() if "type" in g else {}
        parts.append(f"- dataset {ds}: {len(g)} fields {types}, {int(cov_ok[g.index].sum())} with coverage >= {ctx.cfg.brain.min_coverage:.0%}")
    return "\n".join(parts)


def system_prompt(ctx: RunContext) -> str:
    from .validator import BASE_FIELDS, GROUP_FIELDS

    cfg, st = ctx.cfg, ctx.cfg.brain.settings
    return SYSTEM_TEMPLATE.format(
        target_sharpe=cfg.agent.target_sharpe, target_fitness=cfg.agent.target_fitness,
        max_batch=cfg.agent.max_batch, budget=cfg.agent.simulation_budget,
        base_fields=", ".join(sorted(BASE_FIELDS)), group_fields=", ".join(sorted(GROUP_FIELDS)),
        max_fields=cfg.agent.max_fields_per_alpha, max_ops=cfg.agent.max_operators_per_alpha,
        region=st.region, universe=st.universe, delay=st.delay, neutralization=st.neutralization,
        decay=st.decay, truncation=st.truncation, neuts=", ".join(cfg.brain.allowed_neutralizations),
        operator_list=operator_list(ctx), data_summary=data_summary(ctx),
    )


def user_prompt(hypothesis: str, examples: Optional[pd.DataFrame] = None) -> str:
    msg = f"## Research hypothesis\n{hypothesis.strip()}\n"
    if examples is not None and not examples.empty:
        # to_markdown, not str(df): pandas truncates long cells with '...' in str().
        msg += "\n## Examples of previously successful alphas (style reference only)\n" + examples.to_markdown(index=False) + "\n"
    msg += "\nStart by exploring the relevant data fields."
    return msg


NUDGE = (
    "You stopped without calling a tool. {left} simulations are still available. "
    "Continue refining the best candidates (see get_best_results), or call finish if nothing promising is left."
)

"""LangGraph agent: LLM <-> tools loop with budget control, context trimming and run logging.

Graph:
    START -> agent --(tool calls)--> tools --(finished?)--> finalize -> END
               |                        `---(continue)---> agent
               |--(no tool calls, budget left, not nudged yet)--> nudge -> agent
               `--(no tool calls otherwise / max steps)--------> finalize
"""

from __future__ import annotations

import json
import logging
import operator
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from .brain import BrainBackend, make_backend
from .config import RunConfig
from .llm import ChatClient, make_client
from .prompts import NUDGE, PROMPT_VERSION, system_prompt, user_prompt
from .tools import TOOL_MAP, TOOLS, RunContext

log = logging.getLogger(__name__)


class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]  # full transcript (never trimmed)
    steps: int
    nudges: int


# --------------------------------------------------------------------------- logging


class RunLogger:
    def __init__(self, cfg: RunConfig, run_dir: Optional[Path] = None):
        st = cfg.brain.settings
        slug = re.sub(r"[^A-Za-z0-9]+", "-", "_".join(cfg.brain.dataset_ids))[:40]
        name = f"{datetime.now():%Y%m%d_%H%M%S}_{st.region}_{slug}"
        self.dir = Path(run_dir or Path(cfg.runs_dir) / name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0, "reasoning_tokens": 0}
        self.llm_seconds = 0.0
        (self.dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    def event(self, kind: str, **data: Any) -> None:
        self._events.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, default=str) + "\n")
        self._events.flush()

    def add_usage(self, usage: dict, latency: float) -> None:
        for k in self.usage:
            self.usage[k] += usage.get(k, 0) or 0
        self.llm_seconds += latency

    def close(self) -> None:
        self._events.close()


# --------------------------------------------------------------------------- context window


def context_view(messages: list[dict], keep_last_turns: int) -> list[dict]:
    """System + first user message + the last N assistant turns (each with its tool results).

    Whole turns are dropped so every kept assistant message still has its tool results and
    reasoning_content. Older results remain reachable through get_best_results.
    """
    head, rest = messages[:2], messages[2:]
    starts = [i for i, m in enumerate(rest) if m["role"] == "assistant"]
    if len(starts) <= keep_last_turns:
        return messages
    cut = starts[-keep_last_turns]
    note = {"role": "user", "content": f"[{len(starts) - keep_last_turns} earlier turns omitted to save context; "
                                        "use get_best_results to review earlier simulations.]"}
    return head + [note] + rest[cut:]


# --------------------------------------------------------------------------- graph


@dataclass
class RunResult:
    run_dir: Path
    summary: dict
    transcript: list[dict]
    context: RunContext


def build_graph(ctx: RunContext, client: ChatClient, logger: RunLogger):
    cfg = ctx.cfg
    tool_schemas = [t.schema() for t in TOOLS]

    def agent_node(state: AgentState) -> dict:
        view = context_view(state["messages"], cfg.agent.keep_last_turns)
        resp = client.complete(view, tool_schemas)
        logger.add_usage(resp.usage, resp.latency_s)
        calls = resp.message.get("tool_calls") or []
        logger.event("llm", step=state["steps"] + 1, latency_s=round(resp.latency_s, 2), usage=resp.usage,
                     n_context_msgs=len(view), tool_calls=[c["function"]["name"] for c in calls],
                     content=resp.message.get("content", "")[:500])
        return {"messages": [resp.message], "steps": state["steps"] + 1}

    def tools_node(state: AgentState) -> dict:
        out = []
        for call in state["messages"][-1].get("tool_calls", []):
            name, raw = call["function"]["name"], call["function"]["arguments"]
            t0 = time.perf_counter()
            tool = TOOL_MAP.get(name)
            result = tool(ctx, raw) if tool else f"ERROR: unknown tool '{name}'. Available: {list(TOOL_MAP)}"
            if len(result) > cfg.agent.max_tool_result_chars:
                result = result[: cfg.agent.max_tool_result_chars] + "\n...[truncated]"
            logger.event("tool", name=name, args=_safe_json(raw), seconds=round(time.perf_counter() - t0, 2),
                         result=result[:2000])
            out.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        return {"messages": out}

    def nudge_node(state: AgentState) -> dict:
        return {"messages": [{"role": "user", "content": NUDGE.format(left=ctx.budget_left)}], "nudges": state["nudges"] + 1}

    def finalize_node(state: AgentState) -> dict:
        return {}

    def after_agent(state: AgentState) -> str:
        if state["messages"][-1].get("tool_calls"):
            return "tools"
        if state["steps"] < cfg.agent.max_steps and ctx.budget_left > 0 and state["nudges"] < 1:
            return "nudge"
        return "finalize"

    def after_tools(state: AgentState) -> str:
        if ctx.finished or state["steps"] >= cfg.agent.max_steps:
            return "finalize"
        return "agent"

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("nudge", nudge_node)
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", "nudge": "nudge", "finalize": "finalize"})
    g.add_conditional_edges("tools", after_tools, {"agent": "agent", "finalize": "finalize"})
    g.add_edge("nudge", "agent")
    g.add_edge("finalize", END)
    return g.compile()


def run_agent(
    cfg: RunConfig,
    backend: Optional[BrainBackend] = None,
    client: Optional[ChatClient] = None,
    examples: Optional[pd.DataFrame] = None,
    session: Any = None,
    run_dir: Optional[Path] = None,
) -> RunResult:
    """Run one research session. In a notebook pass `session=s` from ace.start_session()."""
    if not cfg.hypothesis.strip():
        raise ValueError("cfg.hypothesis is empty")
    backend = backend or make_backend(cfg.brain, session=session)
    client = client or make_client(cfg.llm)
    ctx = RunContext.build(cfg, backend)
    logger = RunLogger(cfg, run_dir)
    t0 = time.perf_counter()
    init = {
        "messages": [
            {"role": "system", "content": system_prompt(ctx)},
            {"role": "user", "content": user_prompt(cfg.hypothesis, examples)},
        ],
        "steps": 0,
        "nudges": 0,
    }
    logger.event("start", prompt_version=PROMPT_VERSION, model=cfg.llm.model, n_fields=len(ctx.fields), n_operators=len(ctx.operators))
    graph = build_graph(ctx, client, logger)
    # Each agent+tools pair is 2 supersteps; leave headroom for nudges/finalize.
    final = graph.invoke(init, config={"recursion_limit": 2 * cfg.agent.max_steps + 10})
    summary = _write_outputs(ctx, logger, final, time.perf_counter() - t0)
    logger.close()
    return RunResult(logger.dir, summary, final["messages"], ctx)


# --------------------------------------------------------------------------- outputs


def _write_outputs(ctx: RunContext, logger: RunLogger, final: dict, wall_s: float) -> dict:
    d, cfg = logger.dir, ctx.cfg
    (d / "transcript.json").write_text(json.dumps(final["messages"], indent=1, ensure_ascii=False), encoding="utf-8")

    rows, export = [], []
    for c in ctx.history:
        r = c.result
        rows.append({
            "alpha_id": r.alpha_id, "expression": c.expression, "status": r.status, "error": r.error,
            **{f"set_{k}": v for k, v in r.settings.items() if k in ("neutralization", "decay", "truncation")},
            **r.metrics, "failed_checks": ",".join(r.failed_checks), "rationale": c.rationale,
        })
        if r.status == "ok":
            export.append({"alpha_id": r.alpha_id, "alpha_expression": c.expression, "economic_rationale": c.rationale,
                           "settings": r.settings, "metrics": r.metrics, "failed_checks": r.failed_checks})
    pd.DataFrame(rows).to_csv(d / "simulations.csv", index=False)
    (d / "alphas.json").write_text(json.dumps(export, indent=2, ensure_ascii=False), encoding="utf-8")

    ok = [c.result for c in ctx.history if c.result.status == "ok"]
    u = logger.usage
    cost = (u["prompt_tokens"] * cfg.llm.price_input_per_m + u["completion_tokens"] * cfg.llm.price_output_per_m) / 1e6
    n_ctr = ctx.counters
    summary = {
        "prompt_version": PROMPT_VERSION,
        "model": cfg.llm.model,
        "llm_steps": final["steps"],
        "finished_by_agent": ctx.finished,
        "proposed": n_ctr["proposed"],
        "rejected_by_validator": n_ctr["rejected_by_validator"],
        "duplicates": n_ctr["duplicates"],
        "simulated": n_ctr["simulated"],
        "simulation_errors": n_ctr["simulation_errors"],
        "passed_all_checks": n_ctr["passed"],
        "pass_rate": round(n_ctr["passed"] / n_ctr["simulated"], 3) if n_ctr["simulated"] else 0.0,
        "validity_rate": round(1 - n_ctr["rejected_by_validator"] / n_ctr["proposed"], 3) if n_ctr["proposed"] else None,
        "best_sharpe": max((r.metrics.get("sharpe") or -9 for r in ok), default=None),
        "best_fitness": max((r.metrics.get("fitness") or -9 for r in ok), default=None),
        "tokens": u,
        "est_cost_usd": round(cost, 4),
        "llm_seconds": round(logger.llm_seconds, 1),
        "wall_seconds": round(wall_s, 1),
        "agent_summary": ctx.final_summary,
    }
    (d / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.event("end", **{k: v for k, v in summary.items() if k != "agent_summary"})
    return summary


def _safe_json(raw: str):
    try:
        return json.loads(raw)
    except Exception:
        return raw

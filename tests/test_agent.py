import json
from types import SimpleNamespace

import pandas as pd

from alpha_agent.agent import context_view, run_agent
from alpha_agent.brain import AceBrainBackend, MockBrainBackend, SimRequest
from alpha_agent.config import BrainConfig, RunConfig, SimSettings
from alpha_agent.llm import OpenAICompatClient, ScriptedClient, tool_call


def make_cfg(tmp_path, **agent):
    cfg = RunConfig(hypothesis="Cash-flow quality predicts returns.", runs_dir=str(tmp_path))
    cfg.brain.backend = "mock"
    for k, val in agent.items():
        setattr(cfg.agent, k, val)
    return cfg


def test_full_loop_with_scripted_llm(tmp_path):
    good = "rank(ts_backfill(mdl_ocf_q, 10) - ts_backfill(mdl_eps_q, 10))"
    script = [
        {"reasoning_content": "look for cash flow fields", "tool_calls": [tool_call("search_datafields", {"query": "operating cash flow"})]},
        {"reasoning_content": "check syntax", "tool_calls": [tool_call("validate_expression", {"expression": "rank(mdl_ocf_q"})]},
        {"tool_calls": [tool_call("simulate_alphas", {"alphas": [
            {"expression": good, "rationale": "accruals"},
            {"expression": "rank(made_up_field)", "rationale": "x"},
            {"expression": good, "rationale": "dup"},
            {"expression": good, "rationale": "same expr, new settings", "neutralization": "INDUSTRY"},
        ]})]},
        {"tool_calls": [tool_call("get_best_results", {"k": 3})]},
        {"tool_calls": [tool_call("finish", {"summary": "tested accruals"})]},
    ]
    client = ScriptedClient(script)
    res = run_agent(make_cfg(tmp_path), backend=MockBrainBackend(), client=client)

    s = res.summary
    assert s["finished_by_agent"] is True
    assert s["proposed"] == 4
    assert s["rejected_by_validator"] == 1
    assert s["duplicates"] == 1
    assert s["simulated"] == 2  # invalid + duplicate cost nothing
    assert s["llm_steps"] == 5

    # tool results reached the model, including the validator's syntax error
    tool_msgs = [m for m in res.transcript if m["role"] == "tool"]
    assert "mdl_ocf_q" in tool_msgs[0]["content"]
    assert "syntax error" in tool_msgs[1]["content"]
    assert "REJECTED" in tool_msgs[2]["content"] and "DUPLICATE" in tool_msgs[2]["content"]

    # reasoning_content from earlier turns is kept in what we send back (DeepSeek requirement)
    last_request = client.requests[-1]
    assert any(m.get("reasoning_content") == "look for cash flow fields" for m in last_request)

    for f in ["summary.json", "simulations.csv", "alphas.json", "events.jsonl", "transcript.json", "config.json"]:
        assert (res.run_dir / f).exists(), f
    sims = pd.read_csv(res.run_dir / "simulations.csv")
    assert len(sims) == 2 and set(sims["set_neutralization"]) == {"MARKET", "INDUSTRY"}


def test_budget_is_enforced(tmp_path):
    alphas = [{"expression": f"rank(ts_delta(ts_backfill(mdl_rev_q, 10), {d}))", "rationale": "r"} for d in range(5, 15)]
    script = [{"tool_calls": [tool_call("simulate_alphas", {"alphas": alphas})]}] * 3
    res = run_agent(make_cfg(tmp_path, simulation_budget=4, max_steps=3), backend=MockBrainBackend(), client=ScriptedClient(script))
    assert res.summary["simulated"] == 4
    first = [m for m in res.transcript if m["role"] == "tool"][0]["content"]
    assert "budget exhausted" in first
    # result lines keep the order of the batch, skipped ones included
    idx = [int(line[1:line.index("]")]) for line in first.splitlines() if line.startswith("[")]
    assert idx == list(range(1, 11))


def test_nudge_once_then_stop(tmp_path):
    script = [{"content": "I think I'm done"}, {"content": "really done"}]
    client = ScriptedClient(script)
    res = run_agent(make_cfg(tmp_path), backend=MockBrainBackend(), client=client)
    assert res.summary["llm_steps"] == 2
    assert any("simulations are still available" in m["content"] for m in res.transcript if m["role"] == "user")


def test_bad_tool_args_are_returned_to_model(tmp_path):
    script = [
        {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "simulate_alphas", "arguments": "{not json"}}]},
        {"tool_calls": [tool_call("no_such_tool", {})]},
        {"tool_calls": [tool_call("finish", {"summary": "s"})]},
    ]
    res = run_agent(make_cfg(tmp_path), backend=MockBrainBackend(), client=ScriptedClient(script))
    tool_msgs = [m["content"] for m in res.transcript if m["role"] == "tool"]
    assert tool_msgs[0].startswith("ERROR: invalid arguments")
    assert tool_msgs[1].startswith("ERROR: unknown tool")


def test_context_view_drops_whole_turns():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(5):
        msgs += [
            {"role": "assistant", "content": "", "reasoning_content": f"r{i}", "tool_calls": [tool_call("finish", {}, f"id{i}")]},
            {"role": "tool", "tool_call_id": f"id{i}", "content": f"res{i}"},
        ]
    view = context_view(msgs, keep_last_turns=2)
    assert [m.get("reasoning_content") for m in view if m["role"] == "assistant"] == ["r3", "r4"]
    assert view[2]["role"] == "user" and "3 earlier turns omitted" in view[2]["content"]
    # every kept tool message still follows its assistant call
    assert view[3]["role"] == "assistant" and view[4]["tool_call_id"] == "id3"


def test_deepseek_client_keeps_reasoning_and_openai_strips_it():
    from alpha_agent.config import LLMConfig

    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "assistant", "content": "a", "reasoning_content": "why"}]
    ds = OpenAICompatClient(LLMConfig(provider="deepseek"), api_key="x")
    prepared = ds._prepare(msgs)
    assert prepared[1]["reasoning_content"] == "" and prepared[2]["reasoning_content"] == "why"
    oa = OpenAICompatClient(LLMConfig(provider="openai", base_url=None, thinking=False), api_key="x")
    assert all("reasoning_content" not in m for m in oa._prepare(msgs))


# ---------------------------------------------------------------- ace adapter with a fake ace_lib


class FakeResp:
    def __init__(self, code=201, headers=None, body=None):
        self.status_code, self.headers, self._body = code, headers or {}, body or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


def fake_ace(progress_bodies):
    bodies = list(progress_bodies)
    session = SimpleNamespace(get=lambda url: bodies.pop(0))
    stats = {
        "is_stats": pd.DataFrame([{"sharpe": 1.7, "fitness": 1.1, "turnover": 0.2, "longCount": 900, "shortCount": 880}]),
        "is_tests": pd.DataFrame([{"name": "LOW_SHARPE", "result": "PASS", "limit": 1.58, "value": 1.7},
                                  {"name": "CONCENTRATED_WEIGHT", "result": "FAIL", "limit": 0.1, "value": 0.2}]),
    }
    return SimpleNamespace(
        start_session=lambda: session,
        check_session_and_relogin=lambda s: s,
        generate_alpha=lambda regular, **kw: {"type": "REGULAR", "regular": regular, "settings": kw},
        start_simulation=lambda s, data: FakeResp(201, {"Location": "u"}),
        get_specified_alpha_stats=lambda s, alpha_id, data: stats,
    )


def test_ace_backend_extracts_metrics_and_checks(tmp_path):
    ace = fake_ace([FakeResp(200, {"Retry-After": "0"}, {"status": "COMPLETE", "alpha": "A1"})])
    be = AceBrainBackend(BrainConfig(cache_dir=str(tmp_path)), ace_module=ace)
    [r] = be.simulate([SimRequest("rank(close)", SimSettings())])
    assert r.status == "ok" and r.alpha_id == "A1"
    assert r.metrics["sharpe"] == 1.7 and r.metrics["long_count"] == 900
    assert r.failed_checks == ["CONCENTRATED_WEIGHT"]


def test_ace_backend_returns_compiler_message(tmp_path):
    ace = fake_ace([FakeResp(200, {}, {"status": "ERROR", "message": 'Attempted to use unknown variable "foo"'})])
    be = AceBrainBackend(BrainConfig(cache_dir=str(tmp_path)), ace_module=ace)
    [r] = be.simulate([SimRequest("rank(foo)", SimSettings())])
    assert r.status == "error" and "unknown variable" in r.error


def test_find_ace_dir_from_any_cwd(tmp_path, monkeypatch):
    import pytest
    from alpha_agent.brain import find_ace_dir

    lib = tmp_path / "wq" / "alpha_creation_engine-main"
    lib.mkdir(parents=True)
    (lib / "ace_lib.py").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path / "wq")
    assert find_ace_dir("alpha_creation_engine-main") == lib.resolve()
    assert find_ace_dir(str(lib)) == lib.resolve()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="ace_lib.py not found"):
        find_ace_dir("nowhere")


def test_load_ace_lib_reports_missing_package(tmp_path, monkeypatch):
    import sys

    import pytest
    from alpha_agent.brain import load_ace_lib

    (tmp_path / "ace_lib.py").write_text("import package_that_is_not_installed\n")
    monkeypatch.delitem(sys.modules, "ace_lib", raising=False)
    with pytest.raises(RuntimeError, match="pip install package_that_is_not_installed"):
        load_ace_lib(str(tmp_path))
    sys.path.remove(str(tmp_path.resolve()))

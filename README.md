# LLM Alpha Research Agent

An autonomous LLM agent that turns an investment hypothesis into backtested trading signals
("alphas") on WorldQuant BRAIN. The agent plans, looks up data and operator docs, validates its
own expressions, runs simulations, reads the results and refines its candidates until the
simulation budget is spent. Built with **LangGraph** and **native tool calling**. Works with
DeepSeek (thinking mode) and any OpenAI-compatible API.

```mermaid
flowchart LR
    S([start]) --> A[agent: LLM call]
    A -- tool calls --> T[tools]
    T -- continue --> A
    T -- finish / max steps --> F[finalize: write run artifacts]
    A -- no tool call, budget left --> N[nudge] --> A
    A -- no tool call, done --> F
    F --> E([end])
```

| Tool | What it does | Costs budget |
|---|---|---|
| `search_datafields` | BM25 search over field ids and descriptions, filtered by min coverage | no |
| `get_operator_docs` | exact signature and description of operators | no |
| `validate_expression` | static checks: syntax, hallucinated fields/operators, VECTOR handling, complexity | no |
| `simulate_alphas` | batch backtest; returns sharpe/fitness/turnover, failed checks, compiler errors, a verdict (PASS / NEAR / WRONG SIGN? / FAIL) | yes |
| `get_best_results` | leaderboard of the run, so older turns can be dropped from context | no |
| `finish` | ends the run with a summary | no |

## Design notes

- **Validator before simulator.** `simulate_alphas` re-validates every expression and de-duplicates
  (expression + settings) before spending budget. Rejected expressions come back with precise errors
  ("unknown data field 'ebitda_ttm' (did you mean ebitda?)", "'x' is a VECTOR field; wrap it in vec_avg(x)"),
  which lets the model repair its own output.
- **DeepSeek thinking mode + tools.** When `tools` are sent, DeepSeek requires the `reasoning_content` of
  every previous assistant turn to be sent back, or the request fails with HTTP 400. OpenAI rejects the same
  field. `llm.OpenAICompatClient` keeps or strips it per provider. This is why the loop uses plain
  OpenAI-format messages instead of a framework chat-model wrapper.
- **Context management.** The full transcript is kept for logging, but each LLM call sees only the system
  prompt, the task and the last N turns. Whole turns are dropped, so tool results and reasoning stay paired.
- **Guardrails.** Simulation budget, max LLM steps, max batch size, a whitelist for neutralization, a one-time
  nudge if the model stops early, and tool errors returned to the model instead of crashing the run.
- **Every run is saved** under `runs/<timestamp>_<region>_<dataset>/`: `summary.json` (validity rate, pass rate,
  best sharpe, tokens, cost, latency), `simulations.csv`, `alphas.json` (expression + rationale + settings),
  `events.jsonl` (every LLM and tool call), `transcript.json`, `config.json`.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env            # add DEEPSEEK_API_KEY

# no BRAIN account needed: deterministic fake simulator (numbers are not real)
python -m alpha_agent.run --config configs/mock_demo.yaml -v

# real BRAIN (needs WorldQuant's ace_lib.py; set brain.ace_lib_dir)
python -m alpha_agent.run --config configs/deepseek_jpn.yaml \
    --hypothesis "Improving cash conversion relative to peers predicts outperformance" --budget 30
```

From a notebook, reuse an existing BRAIN session:

```python
import sys; sys.path.append(r"D:\WQ_engine\alpha_creation_engine\llm_alpha_agent")
from alpha_agent import RunConfig, run_agent

cfg = RunConfig.from_yaml(r"...\configs\deepseek_jpn.yaml")
cfg.hypothesis = "..."
res = run_agent(cfg, session=s, examples=pd.read_csv("JPN_code.csv").head(10))
res.summary
```

## Tests

```bash
pytest -q
```

The tests use a scripted LLM and the mock simulator: tool routing, budget enforcement, duplicate and
invalid-expression handling, reasoning_content passback, context trimming, and the BRAIN adapter
(metrics extraction, compiler error capture) against a fake `ace_lib`.

## Not in this repo

`ace_lib.py` / `helpful_functions.py` belong to WorldQuant. Simulation results and alpha expressions are
private research output. `.gitignore` excludes `.env`, `runs/`, `cache/` and those files.

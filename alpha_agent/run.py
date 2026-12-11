"""CLI: python -m alpha_agent.run --config configs/deepseek_usa.yaml --hypothesis "..." """

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd
from dotenv import load_dotenv

from .agent import run_agent
from .config import RunConfig


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="LLM agent that researches BRAIN alphas with tool calling")
    p.add_argument("--config", help="YAML config file")
    p.add_argument("--hypothesis", help="Research hypothesis text")
    p.add_argument("--hypothesis-file", help="Read the hypothesis from a text/markdown file")
    p.add_argument("--examples-csv", help="CSV of example alphas to show the model (columns are passed as-is)")
    p.add_argument("--backend", choices=["ace", "mock"])
    p.add_argument("--region")
    p.add_argument("--universe")
    p.add_argument("--dataset", action="append", help="Dataset id (repeatable)")
    p.add_argument("--budget", type=int, help="Max simulations")
    p.add_argument("--max-steps", type=int, help="Max LLM calls")
    p.add_argument("--model")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    load_dotenv()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    cfg = RunConfig.from_yaml(a.config) if a.config else RunConfig()
    if a.hypothesis_file:
        cfg.hypothesis = open(a.hypothesis_file, encoding="utf-8").read()
    if a.hypothesis:
        cfg.hypothesis = a.hypothesis
    if a.backend:
        cfg.brain.backend = a.backend
    if a.region:
        cfg.brain.settings.region = a.region
    if a.universe:
        cfg.brain.settings.universe = a.universe
    if a.dataset:
        cfg.brain.dataset_ids = a.dataset
    if a.budget:
        cfg.agent.simulation_budget = a.budget
    if a.max_steps:
        cfg.agent.max_steps = a.max_steps
    if a.model:
        cfg.llm.model = a.model

    if not cfg.hypothesis.strip():
        p.error('no research hypothesis given. Pass --hypothesis "..." or --hypothesis-file FILE, '
                "or set `hypothesis:` in the YAML config.")

    examples = pd.read_csv(a.examples_csv) if a.examples_csv else None
    res = run_agent(cfg, examples=examples)
    print(json.dumps(res.summary, indent=2, ensure_ascii=False))
    print(f"\nRun saved to {res.run_dir}")


if __name__ == "__main__":
    main()

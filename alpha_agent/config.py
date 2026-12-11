"""Run configuration, loaded from YAML and overridable from the CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: Literal["deepseek", "openai", "openai_compatible"] = "deepseek"
    model: str = "deepseek-v4-flash"
    base_url: Optional[str] = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    # DeepSeek thinking mode. When on, reasoning_content of every past assistant turn
    # must be sent back together with the tool results.
    thinking: bool = True
    reasoning_effort: Optional[Literal["low", "high", "max"]] = "high"
    temperature: Optional[float] = None
    max_retries: int = 4
    timeout_s: float = 300.0
    # USD per 1M tokens, only used for cost reporting. Fill in from the provider's price page.
    price_input_per_m: float = 0.0
    price_output_per_m: float = 0.0


class SimSettings(BaseModel):
    """Default BRAIN simulation settings (mirror ace_lib.generate_alpha arguments)."""

    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    decay: int = 4
    neutralization: str = "MARKET"
    truncation: float = 0.08
    pasteurization: Literal["ON", "OFF"] = "ON"
    test_period: str = "P2Y0M"
    nan_handling: Literal["ON", "OFF"] = "OFF"
    max_trade: Literal["ON", "OFF"] = "OFF"


class BrainConfig(BaseModel):
    backend: Literal["ace", "mock"] = "ace"
    ace_lib_dir: str = "../alpha_creation_engine-main"
    dataset_ids: list[str] = Field(default_factory=lambda: ["fundamental6"])
    data_type: Literal["MATRIX", "VECTOR", "ALL"] = "ALL"
    min_coverage: float = 0.6
    cache_dir: str = "cache"
    concurrent_simulations: int = 3
    settings: SimSettings = Field(default_factory=SimSettings)
    # Neutralizations the agent is allowed to request per alpha.
    allowed_neutralizations: list[str] = Field(
        default_factory=lambda: ["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "STATISTICAL"]
    )


class AgentConfig(BaseModel):
    max_steps: int = 40  # LLM calls
    simulation_budget: int = 40  # total alphas the agent may simulate in one run
    max_batch: int = 10  # alphas per simulate_alphas call
    max_fields_per_alpha: int = 4
    max_operators_per_alpha: int = 8
    keep_last_turns: int = 12  # assistant turns kept verbatim in context; older ones are dropped
    max_tool_result_chars: int = 6000
    # Pass thresholds used to label results for the agent (BRAIN still has the final say).
    target_sharpe: float = 1.58
    target_fitness: float = 1.0


class RunConfig(BaseModel):
    hypothesis: str = ""
    llm: LLMConfig = Field(default_factory=LLMConfig)
    brain: BrainConfig = Field(default_factory=BrainConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    runs_dir: str = "runs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})

"""Provider-agnostic chat client for tool calling.

Messages are plain OpenAI-format dicts. We deliberately do not go through a framework chat
model wrapper because DeepSeek's thinking mode has a strict contract: when `tools` are sent,
every previous assistant message must carry its `reasoning_content`, otherwise the API
returns HTTP 400. OpenAI, on the other hand, does not accept that field. This client keeps
or strips it per provider.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .config import LLMConfig

log = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    message: dict  # assistant message, ready to append to the transcript
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0


class ChatClient(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class OpenAICompatClient:
    def __init__(self, cfg: LLMConfig, api_key: Optional[str] = None):
        from openai import OpenAI

        key = api_key or os.environ.get(cfg.api_key_env)
        if not key:
            raise RuntimeError(f"Set {cfg.api_key_env} (e.g. in .env) to use provider '{cfg.provider}'")
        self.cfg = cfg
        self.client = OpenAI(api_key=key, base_url=cfg.base_url, timeout=cfg.timeout_s, max_retries=0)

    @property
    def keeps_reasoning(self) -> bool:
        return self.cfg.provider == "deepseek" and self.cfg.thinking

    def _prepare(self, messages: list[dict]) -> list[dict]:
        if self.keeps_reasoning:
            # Every assistant turn must have the key, even if the model produced no reasoning.
            return [
                {**m, "reasoning_content": m.get("reasoning_content") or ""} if m["role"] == "assistant" else m
                for m in messages
            ]
        return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        kwargs: dict = {"model": self.cfg.model, "messages": self._prepare(messages)}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        if self.cfg.provider == "deepseek":
            kwargs["extra_body"] = {"thinking": {"type": "enabled" if self.cfg.thinking else "disabled"}}
            if self.cfg.thinking and self.cfg.reasoning_effort:
                kwargs["reasoning_effort"] = self.cfg.reasoning_effort
        elif self.cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort

        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
                if attempt == self.cfg.max_retries:
                    raise
                wait = min(60, 2 ** attempt + random.random())
                log.warning("LLM call failed (%s), retry %d in %.1fs", type(e).__name__, attempt + 1, wait)
                time.sleep(wait)
        latency = time.perf_counter() - t0

        msg = resp.choices[0].message
        extra = msg.model_extra or {}
        out: dict = {"role": "assistant", "content": msg.content or ""}
        reasoning = getattr(msg, "reasoning_content", None) or extra.get("reasoning_content")
        if reasoning:
            out["reasoning_content"] = reasoning
        if msg.tool_calls:
            out["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        return LLMResponse(message=out, usage=_usage(resp.usage), latency_s=latency)


def _usage(u) -> dict:
    if u is None:
        return {}
    d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
    out = {
        "prompt_tokens": d.get("prompt_tokens", 0) or 0,
        "completion_tokens": d.get("completion_tokens", 0) or 0,
    }
    # DeepSeek reports context-cache hits at top level; OpenAI under prompt_tokens_details.
    cached = d.get("prompt_cache_hit_tokens")
    if cached is None:
        cached = (d.get("prompt_tokens_details") or {}).get("cached_tokens")
    out["cached_prompt_tokens"] = cached or 0
    out["reasoning_tokens"] = (d.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return out


class ScriptedClient:
    """Test double: replays a fixed list of assistant messages and records what it was sent."""

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.requests: list[list[dict]] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.requests.append(json.loads(json.dumps(messages)))
        msg = self.script.pop(0) if self.script else {"role": "assistant", "content": "done"}
        return LLMResponse(message={"role": "assistant", "content": "", **msg}, usage={"prompt_tokens": 100, "completion_tokens": 20})


def tool_call(name: str, args: dict, call_id: Optional[str] = None) -> dict:
    """Helper to build a tool_call entry (used by tests and the scripted client)."""
    return {
        "id": call_id or f"call_{name}_{random.randrange(10**8)}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def make_client(cfg: LLMConfig) -> ChatClient:
    return OpenAICompatClient(cfg)

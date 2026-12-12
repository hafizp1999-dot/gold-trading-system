"""Thin wrapper over the Anthropic API used by every AI agent.

Two operations:
  research()   - free-text report, optionally with Claude's server-side web search
  structured() - a validated pydantic object (structured outputs)

Any refusal, truncation or unfinished turn raises AIError: an agent that did not
finish never produces a partial answer for the desk to act on.
"""
from __future__ import annotations

from dataclasses import dataclass

import anthropic


class AIError(RuntimeError):
    pass


@dataclass
class LLMConfig:
    model: str = "claude-opus-5-5"
    analyst_effort: str = "medium"
    decision_effort: str = "high"
    max_searches: int = 6


BETAS = ["server-side-fallback-2026-07-01"]   # on a policy decline the API re-runs on a fallback model


class ClaudeLLM:
    def __init__(self, cfg: LLMConfig, client: anthropic.Anthropic | None = None):
        self.cfg = cfg
        self.client = client or anthropic.Anthropic()

    @staticmethod
    def _check(resp, who: str):
        if resp.stop_reason == "refusal":
            cat = resp.stop_details.category if resp.stop_details else None
            raise AIError(f"{who}: model declined (category={cat})")
        if resp.stop_reason == "max_tokens":
            raise AIError(f"{who}: output hit max_tokens; answer incomplete")

    def research(self, who: str, system: str, prompt: str, web: bool, effort: str | None = None) -> tuple[str, list[str]]:
        tools = [{"type": "web_search_20260318", "name": "web_search", "max_uses": self.cfg.max_searches}] if web else []
        messages = [{"role": "user", "content": prompt}]
        container = None
        kwargs = dict(model=self.cfg.model, max_tokens=16000, system=system, betas=BETAS, fallbacks="default",
                      output_config={"effort": effort or self.cfg.analyst_effort})
        if tools:
            kwargs["tools"] = tools
        resp = self.client.beta.messages.create(messages=messages, **kwargs)
        for _ in range(5):
            if resp.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": resp.content})
            if getattr(resp, "container", None):
                container = resp.container.id
            extra = {"container": container} if container else {}
            resp = self.client.beta.messages.create(messages=messages, **kwargs, **extra)
        if resp.stop_reason == "pause_turn":
            raise AIError(f"{who}: web research still paused after 5 resumes")
        self._check(resp, who)
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise AIError(f"{who}: empty report")
        sources = []
        for b in resp.content:
            if b.type == "web_search_tool_result" and isinstance(b.content, list):
                sources += [r.url for r in b.content if getattr(r, "url", None)]
        return text, sorted(set(sources))

    def structured(self, who: str, system: str, prompt: str, model_cls, effort: str | None = None):
        resp = self.client.beta.messages.parse(
            model=self.cfg.model, max_tokens=16000, system=system, betas=BETAS, fallbacks="default",
            output_config={"effort": effort or self.cfg.analyst_effort},
            messages=[{"role": "user", "content": prompt}], output_format=model_cls,
        )
        self._check(resp, who)
        if resp.parsed_output is None:
            raise AIError(f"{who}: no structured output returned")
        return resp.parsed_output

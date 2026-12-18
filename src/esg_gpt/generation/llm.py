"""Thin client for a local Ollama server.

Design goals: no extra dependencies, pinned sampling parameters, and every call returns the
metadata a reproducible experiment needs (model, digest, parameters, token counts, latency).
Retries only on connection errors and 5xx responses (bounded, exponential backoff); 4xx fails fast.
"""
from __future__ import annotations

import random
import time
from typing import Any

import requests
from pydantic import BaseModel

from esg_gpt import config


class LLMError(RuntimeError):
    pass


class LLMResponse(BaseModel):
    text: str
    model: str
    model_digest: str | None = None
    parameters: dict[str, Any]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float
    thinking: str | None = None


class OllamaClient:
    def __init__(self, model: str = config.DEFAULT_MODEL, base_url: str = config.OLLAMA_URL,
                 temperature: float = config.LLM_TEMPERATURE, seed: int = config.LLM_SEED,
                 num_ctx: int = config.LLM_NUM_CTX, timeout: float = config.LLM_TIMEOUT_S,
                 think: bool = False, max_retries: int = 3) -> None:
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.think, self.max_retries = think, max_retries
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}

    # ------------------------------------------------------------------
    def _request(self, method: str, path: str, **kw) -> requests.Response:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.request(method, self.base_url + path, timeout=self.timeout, **kw)
                if r.status_code < 400:
                    return r
                if r.status_code < 500:
                    raise LLMError(f"Ollama {r.status_code}: {r.text[:300]}")
                last = LLMError(f"Ollama {r.status_code}: {r.text[:300]}")
            except (requests.ConnectionError, requests.Timeout) as e:
                last = e
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt + random.random(), 30))
        raise LLMError(f"Ollama unreachable or failing after {self.max_retries + 1} attempts: {last}")

    def is_up(self) -> bool:
        try:
            requests.get(self.base_url + "/api/version", timeout=3)
            return True
        except requests.RequestException:
            return False

    def installed_models(self) -> dict[str, dict]:
        r = self._request("GET", "/api/tags")
        return {m["name"]: m for m in r.json().get("models", [])}

    def model_digest(self) -> str | None:
        m = self.installed_models().get(self.model)
        return m.get("digest") if m else None

    # ------------------------------------------------------------------
    def chat(self, messages: list[dict], schema: dict | None = None) -> LLMResponse:
        """One chat completion. `schema` (JSON Schema) constrains the output format if given."""
        if self.model not in self.installed_models():
            raise LLMError(f"Model {self.model!r} is not installed; run `ollama pull {self.model}`.")
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                "think": self.think, "options": self.options}
        if schema is not None:
            body["format"] = schema
        t0 = time.perf_counter()
        data = self._request("POST", "/api/chat", json=body).json()
        msg = data.get("message", {})
        text, thinking = msg.get("content", ""), msg.get("thinking")
        if "</think>" in text:   # some Qwen3 builds ignore think=false and put the reasoning in the content
            before, _, text = text.rpartition("</think>")
            thinking = ((thinking or "") + before.replace("<think>", "")).strip() or thinking
            text = text.strip()
        return LLMResponse(text=text, model=self.model, model_digest=self.model_digest(),
                           parameters={**self.options, "think": self.think, "structured": schema is not None},
                           prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"),
                           latency_s=round(time.perf_counter() - t0, 3), thinking=thinking)

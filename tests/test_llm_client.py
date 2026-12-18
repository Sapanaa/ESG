from unittest.mock import MagicMock, patch

import pytest
import requests

from esg_gpt.generation.llm import LLMError, OllamaClient


def resp(status=200, payload=None):
    r = MagicMock(status_code=status, text="boom")
    r.json.return_value = payload or {}
    return r


TAGS = {"models": [{"name": "m:1", "digest": "abc123"}]}
CHAT = {"message": {"content": "hello"}, "prompt_eval_count": 5, "eval_count": 2}


def client(**kw):
    return OllamaClient(model="m:1", max_retries=2, **kw)


def test_chat_returns_metadata_and_pins_parameters():
    with patch("esg_gpt.generation.llm.requests.request") as rq:
        rq.side_effect = lambda m, u, **k: resp(200, TAGS if u.endswith("/api/tags") else CHAT)
        out = client().chat([{"role": "user", "content": "hi"}], schema={"type": "object"})
        body = [c for c in rq.call_args_list if c.args[1].endswith("/api/chat")][0].kwargs["json"]
    assert out.text == "hello" and out.model_digest == "abc123" and out.completion_tokens == 2
    assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 42
    assert body["think"] is False and body["format"] == {"type": "object"} and out.parameters["structured"]


def test_missing_model_gives_clear_error():
    with patch("esg_gpt.generation.llm.requests.request", return_value=resp(200, {"models": []})):
        with pytest.raises(LLMError, match="ollama pull m:1"):
            client().chat([{"role": "user", "content": "hi"}])


def test_4xx_fails_fast_without_retry():
    with patch("esg_gpt.generation.llm.requests.request", return_value=resp(400)) as rq, \
            patch("esg_gpt.generation.llm.time.sleep"):
        with pytest.raises(LLMError, match="400"):
            client()._request("GET", "/x")
    assert rq.call_count == 1


def test_5xx_and_connection_errors_retry_then_fail():
    with patch("esg_gpt.generation.llm.requests.request", side_effect=requests.ConnectionError("down")) as rq, \
            patch("esg_gpt.generation.llm.time.sleep"):
        with pytest.raises(LLMError, match="unreachable"):
            client()._request("GET", "/x")
    assert rq.call_count == 3                                   # 1 try + 2 retries
    seq = [resp(503), resp(200, TAGS)]
    with patch("esg_gpt.generation.llm.requests.request", side_effect=seq), patch("esg_gpt.generation.llm.time.sleep"):
        assert client().installed_models() == {"m:1": TAGS["models"][0]}


def test_inline_reasoning_is_split_from_answer(monkeypatch):
    from esg_gpt.generation.llm import OllamaClient
    c = OllamaClient()
    monkeypatch.setattr(c, "installed_models", lambda: {c.model: {}})
    monkeypatch.setattr(c, "model_digest", lambda: "d")

    class R:
        def json(self):
            return {"message": {"content": "Let me think: 2022?\n</think>\n\nready"}}
    monkeypatch.setattr(c, "_request", lambda *a, **k: R())
    out = c.chat([{"role": "user", "content": "x"}])
    assert out.text == "ready" and "2022" in out.thinking

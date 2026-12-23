"""Headless test of the Streamlit app (evidence-only mode: no model needed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "src" / "esg_gpt" / "app.py")


def ask(q: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    at.text_input(key="question").set_value(q)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def test_bar_chart_request_draws_a_bar_chart():
    at = ask("Compare Portugal and Spain's renewable energy consumption from 2018 to 2021 as a bar chart.")
    charts = at.get("plotly_chart")
    assert len(charts) == 1
    assert '"type":"bar"' in charts[0].proto.spec.replace(" ", "")
    assert "requested: bar" in " ".join(c.value for c in at.caption)


def test_no_data_question_shows_status_and_no_chart():
    at = ask("What was Portugal's Government Effectiveness in 1970?")
    assert any("no data" in e.value for e in at.error)
    assert len(at.get("plotly_chart")) == 0


def test_model_mode_shows_answer_and_grounding(monkeypatch):
    import json
    from types import SimpleNamespace

    class FakeOllama:
        def __init__(self, model=None, **kw):
            self.model = model or "fake"

        def is_up(self):
            return True

        def installed_models(self):
            return {"fake": {}}

        def chat(self, messages, schema=None):
            return SimpleNamespace(text=json.dumps({"answer": "Portugal's renewable share was 31.3% in 2020.", "numbers_used": ["31.3"]}),
                                   model="fake", model_digest=None, parameters={}, prompt_tokens=1, completion_tokens=1, latency_s=0.0)

    import streamlit as st
    st.cache_data.clear()          # the app caches the installed-model list; do not let earlier tests (or a real Ollama) leak in
    monkeypatch.setattr("esg_gpt.generation.llm.OllamaClient", FakeOllama)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.radio[0].set_value("Explain with a local model").run()
    at.text_input(key="question").set_value("What was Portugal's renewable energy consumption in 2020?")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("31.3%" in m.value for m in at.markdown)
    assert any("every number in the answer appears" in s.value for s in at.success)

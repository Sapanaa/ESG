"""ESG-GPT Streamlit interface.   Run:  uv run streamlit run src/esg_gpt/app.py

Question -> parse -> indicator selection (policy v2) -> Evidence Package -> (optional) local LLM -> grounding check -> chart.
The numbers come from World Bank data and are computed by software; the model only explains them. The chart is drawn from
exactly the points held in the Evidence Package. "Evidence only" mode needs no model at all."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from esg_gpt import config, ui
from esg_gpt.evidence.builder import EvidenceBuilder
from esg_gpt.generation.llm import OllamaClient
from esg_gpt.pipeline import IndicatorSelectorV2, Pipeline
from esg_gpt.query.parser import QueryParser
from esg_gpt.visualization.charts import render

# answer-v1 is the better-measured prompt: answer-v2 (rule 9) was followed in 1 of 8 ambiguous answers and changed unrelated answers
# (build-log step 32). Ambiguity is disclosed by this interface itself (candidate table and warning), not by the model.
PROMPT_VERSION = "answer-v1"
EXAMPLES = [
    "What was Portugal's renewable energy consumption in 2020?",
    "Compare Portugal and Spain's renewable energy consumption from 2010 to 2021 as a bar chart.",
    "How has life expectancy in Spain changed since 2000?",
    "Which 5 countries had the lowest under-5 mortality in 2020?",
    "What was Portugal's Government Effectiveness in 1970?",
    "Compare Portugal and Spain on renewable energy consumption in 2020.",
    "How much CO2 does Germany emit?",
    "What was Portugal's stock market return in 2020?",
]
STATUS_STYLE = {
    "answerable": ("success", "Data found for the whole request."),
    "partial": ("warning", "Data found for part of the request."),
    "no_data": ("error", "The dataset has no data for this request."),
    "needs_clarification": ("warning", "The question is ambiguous; clarification is needed."),
    "no_matching_indicator": ("error", "No indicator in the dataset matches this question."),
}

st.set_page_config(page_title="Ask | ESG-GPT", page_icon="💬", layout="wide")
ui.style()


@st.cache_resource(show_spinner="Loading the retrieval model (first start only) ...")
def components():
    return IndicatorSelectorV2(), QueryParser(), EvidenceBuilder()


@st.cache_data(ttl=10, show_spinner=False)
def installed_models() -> list[str]:
    try:
        c = OllamaClient()
        return sorted(c.installed_models()) if c.is_up() else []
    except Exception:
        return []


def use_example(text: str) -> None:
    """Button callback: put the example in the question box and run it on the next rerun."""
    st.session_state["question"] = text
    st.session_state["auto_run"] = True


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    models = installed_models()
    options = ["Evidence only (no model)"] + (["Explain with a local model"] if models else [])
    mode = st.radio("Answer mode", options, help="Evidence only shows the data, chart and checks without any language model.")
    model = None
    if mode.startswith("Explain"):
        default = models.index(config.DEFAULT_MODEL) if config.DEFAULT_MODEL in models else 0
        model = st.selectbox("Local model (Ollama)", models, index=default)
    elif not models:
        st.caption("Explanation mode needs a local language model (Ollama), which is not running here. The app shows the evidence only: data, chart, status and checks.")
    st.caption(f"Prompt `{PROMPT_VERSION}`; indicator selection policy v2 (abstain below "
               f"{config.SELECTION_ABSTAIN_THRESHOLD}, flag ambiguity below a {config.SELECTION_AMBIGUITY_MARGIN} score gap).")
    st.caption("Source: World Bank Sovereign ESG Data Portal. Research prototype: not financial or investment advice.")

# ---------------------------------------------------------------- main
ui.hero("Ask ESG-GPT", "Ask about World Bank ESG indicators in plain language. The numbers are retrieved and computed by software; "
        "the language model only explains them and never calculates.")

with st.form("ask"):
    question = st.text_input("Your question", key="question", label_visibility="collapsed",
                             placeholder="e.g. Compare Portugal and Spain's renewable energy consumption since 2010 as a bar chart")
    submitted = st.form_submit_button("Ask", type="primary")
submitted = bool(st.session_state.pop("auto_run", False) or submitted)

with st.expander("Try an example question", expanded=not submitted):
    cols = st.columns(2)
    for n, ex in enumerate(EXAMPLES):
        cols[n % 2].button(ex, key=f"ex{n}", on_click=use_example, args=(ex,), use_container_width=True)

if submitted and question.strip():
    selector, parser, builder = components()
    pipe = Pipeline(selector=selector, parser=parser, builder=builder,
                    llm=OllamaClient(model=model) if model else None, prompt_version=PROMPT_VERSION)
    with st.spinner("Working ..."):
        res = pipe.run(question.strip())
    pkg, choice = res.package, res.choice

    kind, text = STATUS_STYLE[pkg.answerability]
    getattr(st, kind)(f"**{pkg.answerability.replace('_', ' ')}**: {pkg.answerability_reason or text}")

    left, right = st.columns([2, 3])
    with left, st.container(border=True):
        if res.error:
            st.error(f"The model call failed: {res.error}")
        elif res.answer:
            st.markdown('<p class="card-title">Answer</p>', unsafe_allow_html=True)
            st.markdown(res.answer)
            g = res.grounding
            if g is not None and g.strict_pass:
                st.success("Grounding check: every number in the answer appears in the evidence.")
            elif g is not None:
                st.warning("Grounding check: numbers not found in the evidence: "
                           + ", ".join(g.ungrounded + g.rounded) + ". Treat them with caution.")
        else:
            st.markdown('<p class="card-title">What the data says</p>', unsafe_allow_html=True)
            st.caption("Evidence-only mode: facts are listed from the Evidence Package without a model.")
            rows = [{"Country": o.country, "Year": o.year, "Value": o.display} for o in pkg.observations]
            if rows:
                df = pd.DataFrame(rows)
                if df.Country.nunique() > 1 and df.Year.nunique() > 1:
                    df = df.pivot(index="Year", columns="Country", values="Value")
                st.dataframe(df, use_container_width=True, hide_index=df.index.name != "Year")
            for c in pkg.statistics.per_country:
                bits = []
                if c.latest:
                    bits.append(f"latest {c.latest.display} ({c.latest.year})")
                if c.change and c.change.start and c.change.end:
                    unit = pkg.indicator.change_unit_label if pkg.indicator else ""
                    bits.append(f"change {c.change.start.year} to {c.change.end.year}: {c.change.abs_change_display} {unit}")
                if bits:
                    st.write(f"**{c.country}**: " + "; ".join(bits))
            if pkg.statistics.ranking:
                st.dataframe(pd.DataFrame([{"Rank": r.rank, "Country": r.country, "Value": r.display}
                                           for r in pkg.statistics.ranking.rows]), hide_index=True)
            for n in (pkg.statistics.ranking.notes if pkg.statistics.ranking else []):
                st.caption(n)

    with right, st.container(border=True):
        v = pkg.visualization
        fig = render(v.to_spec()) if v.chart_type != "none" else None
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Chart: {v.chart_type.replace('_', ' ')}"
                       + (f" (requested: {v.requested_type})" if v.requested_type else "")
                       + ". Drawn from exactly the values in the evidence.")
        else:
            st.caption("No chart for this question." + (" " + " ".join(v.notes) if v.notes else ""))

    with st.container(border=True):
        st.markdown('<p class="card-title">How it was answered</p>', unsafe_allow_html=True)
        if pkg.indicator:
            i = pkg.indicator
            colour = ui.PILLAR_COLOURS.get(i.pillar or "", "#64748B")
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.markdown(f"**Indicator**  \n{i.name}  \n`{i.code}`")
            c2.markdown(f'**Pillar**  \n<span class="chip" style="background:{colour}">{i.pillar or "not in framework"}</span>',
                        unsafe_allow_html=True)
            c3.markdown(f"**Unit**  \n{i.unit or 'n/a'}")
        if choice.status == "ambiguous":
            st.warning("Several indicators fit about equally well. The first was used; the others are listed below.")
        elif choice.status == "abstain":
            st.info("The best match was too weak to use, so no indicator was chosen.")
        for w in pkg.data_quality.warnings:
            st.caption(w)
        for a in pkg.data_quality.ambiguous_countries:
            st.caption(f"Ambiguous country '{a['text']}': {', '.join(a['candidates'])}")
        if choice.candidates:
            with st.expander("Other indicators considered"):
                st.dataframe(pd.DataFrame([{"Indicator": c["name"], "Code": c["code"], "Score": c["score"]}
                                           for c in choice.candidates]), hide_index=True)

    with st.expander("Technical details"):
        t1, t2 = st.tabs(["Run details", "Evidence given to the model (JSON)"])
        with t1:
            st.write({"intent": pkg.intent, "countries": [c.name for c in pkg.countries],
                      "selection": choice.status, "margin": choice.margin, "prompt_version": res.prompt_version,
                      "timings_s": {k: round(x, 3) for k, x in res.timings_s.items()}, "llm": res.llm})
        with t2:
            st.json(pkg.llm_view())
elif submitted:
    st.info("Type a question first.")

ui.footer()

"""ESG-GPT web app: landing page.   Run:  uv run streamlit run Home.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from esg_gpt import ui  # noqa: E402

st.set_page_config(page_title="ESG-GPT", page_icon="🌍", layout="wide")
ui.style()
obs, countries, catalog = ui.tables()

ui.hero("ESG-GPT", "Explore World Bank sovereign ESG data for every economy, or ask a question in plain language. "
        "The numbers are retrieved and calculated by software from the World Bank data; a language model, when one is used, "
        "only explains them and never calculates.")
ui.pillar_chips()
st.write("")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Economies", f"{len(countries)}")
c2.metric("Indicators", f"{len(catalog)}")
c3.metric("Years", f"{int(obs['year'].min())} to {int(obs['year'].max())}")
c4.metric("Observations", f"{len(obs):,}")

st.write("")
a, b, c = st.columns(3)
with a, st.container(border=True):
    st.subheader("🌐 Country profile")
    st.write("Pick any of the economies and see its environmental, social and governance indicators, with the latest value, "
             "the recent change, a trend line and how it ranks.")
    st.page_link("pages/2_Country_profile.py", label="Open country profiles")
with b, st.container(border=True):
    st.subheader("🗺️ World map")
    st.write("Choose an indicator and a year and see every economy on a map, with a table you can download.")
    st.page_link("pages/3_World_map.py", label="Open the map")
with c, st.container(border=True):
    st.subheader("💬 Ask a question")
    st.write("Ask in plain language, for example how a country's renewable energy share has changed. "
             "The answer comes with the data, a chart and an automatic check of every number.")
    st.page_link("pages/1_Ask.py", label="Ask ESG-GPT")

st.write("")
st.subheader("Open a country")
names = countries["country"].tolist()
iso_by = dict(zip(countries["country"], countries["iso3"]))
choice = st.selectbox("Economy", names, index=names.index("Portugal") if "Portugal" in names else 0, label_visibility="collapsed")
if st.button("Open profile"):
    st.session_state["selected_iso3"] = iso_by[choice]
    st.switch_page("pages/2_Country_profile.py")

with st.expander("How it works and what to keep in mind"):
    st.markdown(
        "- **Indicators.** The World Bank portal has 195 indicators; 78 belong to its ESG Framework (Environment, Social, "
        "Governance) and the rest are supplementary, such as GDP or population.\n"
        "- **Gaps are normal.** About half of all country-indicator-year values are missing. The app shows what exists "
        "and says when something does not exist.\n"
        "- **Questions.** The question is parsed by rules, the indicator is chosen by a sentence-embedding model "
        "(with a warning when two indicators fit equally well), and the answer is computed from the data before any "
        "model is involved.\n"
        "- **Model.** The explanation mode needs a local language model. On a public server only the evidence mode runs.")
ui.footer()

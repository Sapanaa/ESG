"""Page: country profile for any of the economies in the dataset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from esg_gpt import country_profile as P  # noqa: E402
from esg_gpt import ui  # noqa: E402

st.set_page_config(page_title="Country profile | ESG-GPT", page_icon="🌐", layout="wide")
ui.style()
obs, countries, catalog = ui.tables()


@st.cache_data(show_spinner=False)
def profile_for(iso3: str, window: int, _obs, _catalog):
    return P.profile(_obs, _catalog, iso3, window)


names = countries["country"].tolist()
iso_by = dict(zip(countries["country"], countries["iso3"]))
name_by = dict(zip(countries["iso3"], countries["country"]))

wanted = str(st.query_params.get("country") or st.session_state.get("selected_iso3") or "PRT").upper()
wanted_name = name_by.get(wanted, "Portugal")
index = names.index(wanted_name) if wanted_name in names else 0

with st.sidebar:
    st.header("Profile settings")
    window = st.slider("Change window (years)", 5, 30, 10,
                       help="The change is measured from the earliest observation within this many years before the latest one.")

ui.hero("Country profile", "Environmental, social and governance indicators for any of the 214 economies: latest value, recent change, trend and rank.")
name = st.selectbox("Choose an economy", names, index=index)
iso = iso_by[name]
st.query_params["country"] = iso
st.session_state["selected_iso3"] = iso

row = countries[countries["iso3"] == iso].iloc[0]
meta = [row.get(k) for k in ("region", "income_group", "climate")]
st.subheader(name)
st.caption(" | ".join(str(m) for m in meta if isinstance(m, str) and m))

cov = P.coverage(obs, catalog, iso)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Indicators with data", f"{cov['indicators_with_data']} of {cov['indicators_total']}")
m2.metric("ESG Framework indicators with data", f"{cov['framework_with_data']} of {cov['framework_total']}")
m3.metric("Years with data", f"{cov['first_year']} to {cov['last_year']}" if cov["first_year"] else "none")
m4.metric("Observations", f"{cov['n_observations']:,}")

prof = profile_for(iso, window, obs, catalog)
if prof.empty:
    st.warning(f"The dataset has no observations for {name}.")
    ui.footer()
    st.stop()

tabs = st.tabs([f"{p} ({cov['by_pillar'][p][0]} of {cov['by_pillar'][p][1]})" for p in P.PILLARS + [P.OTHER]])
for tab, pillar in zip(tabs, P.PILLARS + [P.OTHER]):
    with tab:
        sub = prof[prof["pillar"] == pillar]
        if sub.empty:
            st.info(f"No indicators in this group have data for {name}.")
            continue
        view = sub[["group", "indicator", "latest", "latest_year", "change_label", "ref_year", "trend"]].copy()
        view["rank"] = [f"{int(r)} of {int(n)}" if pd.notna(r) else "n/a" for r, n in zip(sub["rank"], sub["n_ranked"])]
        st.dataframe(
            view, hide_index=True, use_container_width=True,
            column_config={
                "group": st.column_config.TextColumn("Group"),
                "indicator": st.column_config.TextColumn("Indicator", width="large"),
                "latest": st.column_config.TextColumn("Latest value"),
                "latest_year": st.column_config.NumberColumn("Year", format="%d"),
                "change_label": st.column_config.TextColumn("Change"),
                "ref_year": st.column_config.NumberColumn("Since", format="%d"),
                "trend": st.column_config.LineChartColumn("Trend (observed values)"),
                "rank": st.column_config.TextColumn("Rank (1 = highest)"),
            })
        st.caption("Change is measured against the earliest observation in the window; 'n/a' means there was none. "
                   "Rank compares the value with all economies that have a value in the same year. "
                   "Trend lines use observed values only. Higher is not always better.")

st.divider()
st.subheader("Explore one indicator")
labels = prof.set_index("indicator_code")["indicator"].to_dict()
code = st.selectbox("Indicator", list(labels), format_func=lambda c: labels[c])
others = st.multiselect("Compare with", [n for n in names if n != name], max_selections=4)
isos = [iso] + [iso_by[n] for n in others]
s = P.series(obs, code, isos)
unit = prof.loc[prof["indicator_code"] == code, "unit"].iloc[0]
fig = go.Figure()
for i in isos:
    d = s[s["iso3"] == i]
    if d.empty:
        st.caption(f"{name_by[i]} has no observations for this indicator.")
        continue
    full = pd.Series(d["value"].values, index=d["year"].values).reindex(range(int(d["year"].min()), int(d["year"].max()) + 1))
    fig.add_trace(go.Scatter(x=full.index, y=full.values, mode="lines+markers", name=name_by[i], connectgaps=False))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=unit or None, xaxis_title=None,
                  legend=dict(orientation="h", y=-0.15), template="simple_white")
st.plotly_chart(fig, use_container_width=True)
st.caption("A break in a line is a year without an observation; nothing is filled in.")

st.download_button("Download this profile (CSV)", prof.drop(columns=["trend"]).to_csv(index=False).encode("utf-8"),
                   file_name=f"esg_profile_{iso}.csv", mime="text/csv")
ui.footer()

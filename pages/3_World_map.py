"""Page: world map of one indicator in one year."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from esg_gpt import country_profile as P  # noqa: E402
from esg_gpt import ui  # noqa: E402
from esg_gpt.evidence.formatting import fmt  # noqa: E402

st.set_page_config(page_title="World map | ESG-GPT", page_icon="🗺️", layout="wide")
ui.style()
obs, countries, catalog = ui.tables()

ui.hero("World map", "Pick an indicator and a year to see every economy on one map, with a downloadable table.")
cat = catalog.assign(pillar=P._pillar(catalog))
order = {p: i for i, p in enumerate(P.PILLARS + [P.OTHER])}
cat = cat.assign(_o=cat["pillar"].map(order)).sort_values(["_o", "indicator_name"])
labels = {r.indicator_code: f"{r.indicator_name} ({r.pillar})" for r in cat.itertuples()}
code = st.selectbox("Indicator", list(labels), format_func=lambda c: labels[c],
                    index=list(labels).index("EG.FEC.RNEW.ZS") if "EG.FEC.RNEW.ZS" in labels else 0)
years, default = P.map_year_options(obs, code, len(countries))
if not years:
    st.warning("This indicator has no observations.")
    ui.footer()
    st.stop()
year = st.select_slider("Year", options=years, value=default,
                        help="Defaults to the latest year in which at least half of the economies have a value.")
df = P.map_frame(obs, countries, code, year)
unit = cat.loc[cat["indicator_code"] == code, "unit"].iloc[0]
unit = "" if unit is None or str(unit) in ("nan", "") else str(unit)

st.caption(f"{len(df)} of {len(countries)} economies have a value for {year}. Economies without a value are left blank.")
fig = px.choropleth(df, locations="iso3", color="value", hover_name="country",
                    hover_data={"iso3": False, "value": ":.2f", "region": True, "income_group": True},
                    color_continuous_scale="Teal", projection="natural earth", labels={"value": unit or "value"})
fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(title=unit or None))
st.plotly_chart(fig, use_container_width=True)

if len(df):
    hi, lo = df.iloc[0], df.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Highest", f"{fmt(float(hi['value']))} {unit}".strip(), hi["country"])
    c2.metric("Lowest", f"{fmt(float(lo['value']))} {unit}".strip(), lo["country"], delta_color="off")
    c3.metric("Median", f"{fmt(float(df['value'].median()))} {unit}".strip())
    with st.expander("Table of values"):
        st.dataframe(df.rename(columns={"iso3": "ISO3", "country": "Economy", "region": "Region",
                                        "income_group": "Income group", "value": "Value"}),
                     hide_index=True, use_container_width=True)
        st.download_button("Download (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"esg_map_{code}_{year}.csv", mime="text/csv")
ui.footer()

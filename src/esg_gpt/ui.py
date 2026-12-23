"""Shared Streamlit helpers for the multipage app (cached data loading, common style, hero header, footer)."""
from __future__ import annotations

import streamlit as st

from esg_gpt import country_profile as P

PILLAR_COLOURS = {"Environment": "#15803D", "Social": "#1D4ED8", "Governance": "#7C3AED"}

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px;}
html, body, [class*="css"] {font-feature-settings: "cv02", "cv03", "cv04", "cv11";}
h1, h2, h3 {letter-spacing: -0.015em; color: #0B3B37;}
#MainMenu, footer, .stDeployButton {visibility: hidden;}

/* hero banner */
.hero {background: linear-gradient(120deg, #0F766E 0%, #0E5F59 55%, #134E4A 100%); color: #FFFFFF;
       border-radius: 18px; padding: 28px 34px; margin: 0 0 1.4rem 0; box-shadow: 0 6px 24px rgba(15,118,110,.22);}
.hero h1 {color: #FFFFFF; margin: 0 0 .35rem 0; font-size: 2.1rem; padding: 0;}
.hero p {color: #D5EFEA; margin: 0; font-size: 1.04rem; line-height: 1.5; max-width: 820px;}
.hero .tag {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
            border-radius: 999px; padding: 2px 12px; font-size: .78rem; margin-bottom: .7rem; letter-spacing: .04em;}

/* metric tiles */
div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D9E7E4; border-left: 5px solid #0F766E;
                             border-radius: 12px; padding: 14px 18px; box-shadow: 0 1px 3px rgba(11,59,55,.06);}
div[data-testid="stMetricValue"] {color: #0B3B37; font-weight: 700;}
div[data-testid="stMetricLabel"] p {color: #4B635F; font-size: .85rem; text-transform: uppercase; letter-spacing: .05em;}

/* bordered containers (cards) */
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px; border-color: #D9E7E4; background: #FFFFFF;
    box-shadow: 0 1px 4px rgba(11,59,55,.06); transition: box-shadow .15s ease, transform .15s ease;}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {box-shadow: 0 6px 18px rgba(11,59,55,.12);}

/* tabs, buttons, inputs, sidebar */
button[data-baseweb="tab"] {font-weight: 600; padding: 10px 18px;}
.stButton > button, .stFormSubmitButton > button, a[data-testid="stPageLink-NavLink"] {border-radius: 10px;}
.stButton > button[kind="primary"], .stFormSubmitButton > button {background: #0F766E; border-color: #0F766E; color: #FFFFFF;}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {background: #0B5F58; border-color: #0B5F58; color: #FFFFFF;}
a[data-testid="stPageLink-NavLink"] {background: #E6F4F1; font-weight: 600; color: #0B3B37;}
a[data-testid="stPageLink-NavLink"]:hover {background: #CDEAE5;}
section[data-testid="stSidebar"] {background: #F1F7F6; border-right: 1px solid #D9E7E4;}
div[data-testid="stExpander"] {border-radius: 12px; border-color: #D9E7E4;}
div[data-testid="stDataFrame"] {border-radius: 10px; overflow: hidden;}

/* pillar chips */
.chip {display: inline-block; border-radius: 999px; padding: 3px 14px; font-size: .82rem; font-weight: 600; color: #FFFFFF; margin-right: 8px;}
.footer-note {color: #5B706C; font-size: .82rem; line-height: 1.5;}
.card-title {font-size: .8rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: #0F766E; margin: 0 0 .4rem 0;}
.stFormSubmitButton > button {padding: .55rem 2rem; font-weight: 600;}
div[data-testid="stForm"] {border: none; padding: 0;}
div[data-testid="stForm"] input {font-size: 1.05rem; padding: .75rem 1rem;}
</style>
"""


@st.cache_data(show_spinner="Loading the World Bank data ...")
def tables():
    """(observations, countries, catalog), loaded once per server process."""
    return P.load_tables()


def style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, tag: str = "World Bank Sovereign ESG Data") -> None:
    """Page header banner (replaces st.title)."""
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def pillar_chips() -> None:
    chips = "".join(f'<span class="chip" style="background:{c}">{p}</span>' for p, c in PILLAR_COLOURS.items())
    st.markdown(chips, unsafe_allow_html=True)


def footer() -> None:
    st.divider()
    st.markdown('<p class="footer-note">Source: World Bank Sovereign ESG Data Portal (workbook dated 2026-09-10). '
                "Values are shown as published; missing years are never filled in. "
                "Research prototype, not financial or investment advice.</p>", unsafe_allow_html=True)

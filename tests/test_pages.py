"""Smoke tests of the multipage app (real data, headless). Each page must run without an exception."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def run(path: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / path), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def test_home_runs_and_shows_metrics():
    at = run("Home.py")
    assert len(at.metric) == 4


def test_profile_default_country_has_tabs_and_metrics():
    at = run("pages/2_Country_profile.py")
    assert at.selectbox[0].value == "Portugal"
    assert len(at.metric) == 4 and len(at.tabs) == 4


def test_profile_for_another_economy():
    at = run("pages/2_Country_profile.py")
    at.selectbox[0].select("Brazil").run()
    assert not at.exception, at.exception
    assert any("Brazil" in s.value for s in at.subheader)


def test_every_economy_profile_builds_without_error():
    from esg_gpt import country_profile as P
    obs, countries, catalog = P.load_tables()
    assert len(countries) == 214
    for iso in countries["iso3"]:
        P.coverage(obs, catalog, iso)
    for iso in ("PRT", "BRA", "CHN", "USA", "NGA"):
        assert not P.profile(obs, catalog, iso).empty


def test_world_map_page_runs():
    at = run("pages/3_World_map.py")
    assert len(at.metric) == 3

import pytest

from esg_gpt.data.countries import default_resolver, normalise

R = default_resolver()


@pytest.mark.parametrize("text,iso", [
    ("Portugal", "PRT"), ("portugal", "PRT"), ("  PORTUGAL ", "PRT"), ("PRT", "PRT"), ("prt", "PRT"),
    ("UK", "GBR"), ("United Kingdom", "GBR"), ("USA", "USA"), ("United States of America", "USA"),
    ("Bahamas", "BHS"), ("Bahamas, The", "BHS"), ("Gambia", "GMB"), ("Egypt", "EGY"),
    ("South Korea", "KOR"), ("Turkey", "TUR"), ("Türkiye", "TUR"), ("Cote d'Ivoire", "CIV"),
    ("Côte d’Ivoire", "CIV"), ("Ivory Coast", "CIV"), ("Czech Republic", "CZE"), ("Vietnam", "VNM"),
    ("St. Lucia", "LCA"), ("Saint Lucia", "LCA"), ("The Netherlands", "NLD"), ("Holland", "NLD"),
    ("Guinea", "GIN"), ("Sudan", "SDN"), ("Niger", "NER"), ("Nigeria", "NGA"),
])
def test_resolves(text, iso):
    r = R.resolve(text)
    assert r.state == "resolved" and r.country.iso3 == iso


@pytest.mark.parametrize("text,isos", [("Korea", {"KOR", "PRK"}), ("Congo", {"COD", "COG"})])
def test_ambiguous_never_picks(text, isos):
    r = R.resolve(text)
    assert r.state == "ambiguous" and r.country is None
    assert {c.iso3 for c in r.candidates} == isos


@pytest.mark.parametrize("text", ["Europe", "World", "OECD", "Hong Kong", "Taiwan"])
def test_unavailable_has_reason(text):
    r = R.resolve(text)
    assert r.state == "unavailable" and r.reason


@pytest.mark.parametrize("text", ["Atlantis", "", "Narnia"])
def test_unresolved(text):
    assert R.resolve(text).state == "unresolved"


def test_fuzzy_typos_and_guards():
    assert R.resolve("Portugual").country.iso3 == "PRT"
    assert R.resolve("Germnay").country.method == "fuzzy"
    assert R.resolve("Austrlia").state == "ambiguous"          # AUS vs AUT: no silent pick
    assert R.resolve("Nigerr", allow_fuzzy=True).state == "unresolved"  # short names never fuzzy
    assert R.resolve("Portugual", allow_fuzzy=False).state == "unresolved"


def test_normalise():
    assert normalise("Bahamas, The") == "bahamas"
    assert normalise("Côte d’Ivoire") == "cote divoire"
    assert normalise("Trinidad & Tobago") == "trinidad and tobago"


def test_find_in_text():
    f = lambda q: [(x.state, x.country.iso3 if x.country else None) for x in R.find_in_text(q)]
    assert f("Compare Portugal and Spain's CO2 emissions") == [("resolved", "PRT"), ("resolved", "ESP")]
    assert f("Tell us about the World Bank data") == []          # 'us' and 'World Bank' ignored
    assert f("the US versus UK") == [("resolved", "USA"), ("resolved", "GBR")]
    assert f("South Korea and Korea") [0] == ("resolved", "KOR")  # longest match wins
    assert f("data for Europe")[0][0] == "unavailable"

import pandas as pd
import pytest

from esg_gpt import config

Q = pd.read_csv(config.BENCHMARK / "retrieval_queries.csv", keep_default_na=False)
CAT = pd.read_parquet(config.INDICATOR_CATALOG).set_index("indicator_code")


def test_ids_and_queries_unique():
    assert Q.query_id.is_unique and Q["query"].str.lower().is_unique


def test_every_framework_indicator_has_queries_in_dev_or_test():
    core = Q[Q.scope == "core"]
    assert set(core.gold_indicator_code) == set(CAT.index[CAT.in_framework])
    assert core.groupby("gold_indicator_code").size().min() >= 2


def test_scope_matches_catalog():
    for r in Q.itertuples():
        if r.scope == "core":
            assert CAT.loc[r.gold_indicator_code, "in_framework"]
        elif r.scope == "extended":
            assert r.gold_indicator_code in CAT.index and not CAT.loc[r.gold_indicator_code, "in_framework"]
        else:
            assert r.gold_indicator_code == "" and r.acceptable_codes == ""


def test_acceptable_codes_exist_and_differ_from_gold():
    for r in Q.itertuples():
        for a in filter(None, r.acceptable_codes.split("|")):
            assert a in CAT.index and a != r.gold_indicator_code


def test_split_rule_is_the_documented_one():
    assert set(Q.split) == {"dev", "test"}
    pos = Q.groupby(["scope", "category"]).cumcount()
    assert list(Q.split) == ["test" if j % 5 in (1, 3) else "dev" for j in pos]


def test_dev_and_test_have_the_same_category_mix():
    """Guards against the original flaw (test was 74% paraphrases)."""
    share = Q.groupby("category").split.apply(lambda s: (s == "test").mean())
    assert share.between(0.25, 0.55).all(), share.to_dict()
    cat_mix = pd.crosstab(Q.split, Q.category, normalize="index")
    assert (cat_mix.loc["dev"] - cat_mix.loc["test"]).abs().max() < 0.08


def test_test_split_is_big_enough_per_scope():
    t = Q[Q.split == "test"].scope.value_counts()
    assert t["core"] >= 60 and t["extended"] >= 8 and t["no_match"] >= 5


def test_all_unverified_until_a_human_checks():
    assert (Q.gold_verified.astype(str).str.lower() == "false").all()
    assert Q.scope.value_counts().get("no_match", 0) >= 15

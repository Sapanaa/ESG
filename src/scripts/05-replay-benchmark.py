"""05 - Replay the benchmark through the deterministic layer (no parser, no LLM).

For every question the GOLD structured fields (indicator, countries, years) are fed to
repository + analytics and the numbers are compared with the draft `expected_answer`.
Also scores country extraction from the raw question text with the CountryResolver.

This isolates the deterministic layer: a failure here is a data/analytics bug, never a
parser or LLM bug. Agreement proves consistency with the raw data, NOT correctness
against the portal (gold rows are still gold_verified=False until checked by hand).

Outputs: results/deterministic_replay.csv, results/deterministic_replay_summary.json
Run:     uv run python src/scripts/05-replay-benchmark.py
"""
from __future__ import annotations

import json
import math

import pandas as pd

from esg_gpt import config
from esg_gpt.analytics import stats
from esg_gpt.analytics.compare import compare
from esg_gpt.data.countries import default_resolver
from esg_gpt.data.repository import ObservationRepository
from esg_gpt.visualization.charts import choose_chart_type

TOL = 5e-4  # expected values are rounded to 4 decimals


def close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(float(a), float(b), abs_tol=TOL, rel_tol=1e-9)


def series_of(res, iso) -> pd.Series:
    df = res.frame()
    d = df[df.iso3 == iso]
    return pd.Series(d.value.values, index=d.year.values, dtype=float)


def check_question(repo: ObservationRepository, row: pd.Series) -> list[tuple[str, bool, str]]:
    exp = json.loads(row.expected_answer)
    code = row.gold_indicator_code if isinstance(row.gold_indicator_code, str) else None
    isos = [c for c in str(row.gold_countries).split("|") if c and c != "nan"]
    a = None if pd.isna(row.gold_start_year) else int(row.gold_start_year)
    b = None if pd.isna(row.gold_end_year) else int(row.gold_end_year)
    out: list[tuple[str, bool, str]] = []

    if code is None:
        return [("skipped_needs_retrieval_layer", True, "no gold indicator (out of scope)")]

    if "indicator_name" in exp:                                       # definition
        name = repo.indicator_info(code).name
        out.append(("indicator_name", name == exp["indicator_name"], name))
        out.append(("definition_text_available", repo.indicator_info(code).definition is not None,
                    "KNOWN GAP: definition not in workbook, to be sourced"))
        return out

    if "top" in exp:                                                  # ranking
        cs = repo.get_cross_section(code, exp["year"])
        r = stats.rank([(x.iso3, x.country, x.value) for x in cs.rows], cs.year, exp["order"], len(exp["top"]))
        got = [(x.iso3, round(x.value, 4)) for x in r.rows]
        want = [(x["iso3"], x["value"]) for x in exp["top"]]
        tied = set(exp.get("tied_iso3_at_cutoff", []))
        cut = want[-1][1]
        values_ok = [v for _, v in got] == [v for _, v in want]
        # outside a tie the economies must match exactly; inside it any member of the tied set is valid
        iso_ok = all((g[0] == w[0]) if w[1] != cut or not tied else (g[0] in tied)
                     for g, w in zip(got, want))
        out.append(("ranking_values", values_ok, f"got {got[:3]}.. want {want[:3]}.."))
        out.append(("ranking_economies", iso_ok, f"tied set {sorted(tied)}" if tied else ""))
        out.append(("ranking_tie_reported", bool(tied) == bool(r.notes), f"notes={r.notes}"))
        return out

    series = repo.get_series(code, isos, a, b)
    info = series.indicator
    comp = compare(series) if len(isos) >= 1 else None
    for iso in isos:
        e = exp[iso]
        cov = next(c for c in series.coverage if c.iso3 == iso)
        s = series_of(series, iso) if cov.status in ("ok", "partial") else pd.Series(dtype=float)

        if "available" in e:                                          # missing-data questions
            out.append((f"{iso}.unavailable", (not e["available"]) and cov.status in
                        ("no_data_for_period", "no_data_for_indicator"), cov.status))
            out.append((f"{iso}.first_year", e["earliest_year"] == cov.first_year, str(cov.first_year)))
            out.append((f"{iso}.last_year", e["latest_year"] == cov.last_year, str(cov.last_year)))
        elif "mean" in e:                                             # average
            st = stats.summary_stats(s, a, b)
            out += [(f"{iso}.mean", close(st.mean, e["mean"]), f"{st.mean}"),
                    (f"{iso}.n_obs", st.n_obs == e["n_obs"], f"{st.n_obs}")]
        elif "abs_change" in e:                                       # change
            c = stats.change(s, a, b, info.is_percent)
            out += [(f"{iso}.start", close(c.start.value, e["start_value"]), ""),
                    (f"{iso}.end", close(c.end.value, e["end_value"]), ""),
                    (f"{iso}.abs_change", close(c.abs_change, e["abs_change"]), ""),
                    (f"{iso}.pct_change", close(c.pct_change, e["pct_change"]), ""),
                    (f"{iso}.pp_vs_pct_unit", info.is_percent == e["unit_is_percent"],
                     f"is_percent={info.is_percent}")]
        elif "n_obs" in e:                                            # trend / compare
            c = stats.change(s, a, b, info.is_percent)
            n = int(stats.summary_stats(s, a, b).n_obs)
            out += [(f"{iso}.start_year", c.start.year == e["start_year"], str(c.start.year)),
                    (f"{iso}.start_value", close(c.start.value, e["start_value"]), ""),
                    (f"{iso}.end_year", c.end.year == e["end_year"], str(c.end.year)),
                    (f"{iso}.end_value", close(c.end.value, e["end_value"]), ""),
                    (f"{iso}.n_obs", n == e["n_obs"], str(n))]
            if a is not None and b is not None:
                out.append((f"{iso}.missing_years", len(cov.missing_years) == e["missing_years_in_request"],
                            f"{len(cov.missing_years)} missing"))
        elif "value" in e:                                            # lookup / latest
            if a is not None and a == b:
                v = series_of(series, iso).get(a)
                out.append((f"{iso}.value", close(v, e["value"]), f"{v}"))
            else:
                p = stats.latest(s)
                out += [(f"{iso}.latest_year", p.year == e["year"], str(p.year)),
                        (f"{iso}.latest_value", close(p.value, e["value"]), "")]
    if "difference_first_minus_second" in exp:
        out.append(("difference", close(comp.difference_first_minus_second,
                                        exp["difference_first_minus_second"]), f"{comp.difference_first_minus_second}"))
    return out


def main() -> None:
    global repo
    repo = ObservationRepository()
    res = default_resolver()
    qs = pd.read_csv(config.BENCHMARK / "questions.csv")

    rows, country_rows = [], []
    for q in qs.itertuples():
        try:
            for name, ok, detail in check_question(repo, pd.Series(q._asdict())):
                rows.append((q.question_id, q.question_type, name, ok, detail))
        except Exception as e:  # a crash is a failed check, never silently skipped
            rows.append((q.question_id, q.question_type, "EXCEPTION", False, f"{type(e).__name__}: {e}"))

        n_c = len([c for c in str(q.gold_countries).split("|") if c and c != "nan"])
        single = (not pd.isna(q.gold_start_year)) and q.gold_start_year == q.gold_end_year
        got_chart = choose_chart_type(q.gold_intent, n_c, single)
        rows.append((q.question_id, q.question_type, "chart_type", got_chart == q.expected_chart,
                     f"got {got_chart}, expected {q.expected_chart}"))

        gold = {c for c in str(q.gold_countries).split("|") if c and c != "nan"}
        found = {r.country.iso3 for r in res.find_in_text(q.question) if r.state == "resolved"}
        country_rows.append((q.question_id, gold == found, sorted(gold), sorted(found)))

    df = pd.DataFrame(rows, columns=["question_id", "question_type", "check", "passed", "detail"])
    df["known_gap"] = df.detail.str.startswith("KNOWN GAP")
    gaps = df[df.known_gap & ~df.passed]
    df = df[~(df.known_gap & ~df.passed)]
    config.RESULTS.mkdir(exist_ok=True)
    pd.concat([df, gaps]).sort_values("question_id").to_csv(config.RESULTS / "deterministic_replay.csv", index=False)

    per_q = df.groupby("question_id").passed.all()
    cty_ok = sum(1 for _, ok, *_ in country_rows if ok)
    summary = {
        "n_questions": len(qs),
        "n_checks": len(df),
        "checks_passed": int(df.passed.sum()),
        "questions_all_checks_passed": int(per_q.sum()),
        "known_gaps": gaps[["question_id", "check"]].to_dict("records"),
        "failed_checks": df[~df.passed][["question_id", "check", "detail"]].to_dict("records"),
        "country_extraction_correct": cty_ok,
        "country_extraction_failures": [{"id": i, "gold": g, "found": f} for i, ok, g, f in country_rows if not ok],
        "data_provenance": repo.provenance(),
    }
    (config.RESULTS / "deterministic_replay_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "data_provenance"}, indent=2))


if __name__ == "__main__":
    main()

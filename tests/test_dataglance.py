import numpy as np
import pandas as pd
import pytest
from scipy import stats

import dataglance as dg
from dataglance._compare import _holm


def codes(g):
    return {(f.column, f.code) for f in g.all_flags}


# ------------------------------------------------------------------ types
@pytest.mark.parametrize("values, kind", [
    ([1.5, 2.5, 3.0, 4.0, 5.5], "number"),
    (["1,200", "35", "64.10%", "7", "12"], "number as text"),
    (["2026-01-01", "2026-02-03", "2026-03-04", "2026-04-05", "2026-05-06"], "date as text"),
    (["a", "b", "a", "b", "c"], "category"),
    (["yes", "no", "yes", "no", "yes"], "boolean"),
    ([0, 1, 1, 0, 1], "boolean"),
    ([7, 7, 7, 7, 7], "constant"),
    ([None, None, "N/A", "", " "], "empty"),
])
def test_infer_kind(values, kind):
    assert dg.infer_kind(pd.Series(values)) == kind


def test_infer_kind_id_and_text_and_nullable_dtypes():
    assert dg.infer_kind(pd.Series(range(100000, 100100))) == "id"
    long = pd.Series([f"This is a long free-text comment number {i} about the school" for i in range(60)])
    assert dg.infer_kind(long) == "text"
    assert dg.infer_kind(pd.Series([1, 2, None, 4, 5, 6], dtype="Int64")) == "number"
    assert dg.infer_kind(pd.Series(["x", "y", None, "x"], dtype="string")) == "category"
    assert dg.infer_kind(pd.Series([True, False, None], dtype="boolean")) == "boolean"
    assert dg.infer_kind(pd.Series(pd.to_datetime(["2026-01-01", "2026-02-01"]))) == "date"
    assert dg.infer_kind(pd.Series([1.0, 0.0, 1.0, np.nan], dtype=object)) == "boolean"     # bools after a concat
    assert dg.infer_kind(pd.Series([1.5, 2, 3.25, 4, None], dtype=object)) == "number"


# ------------------------------------------------------------------ describe on the example
@pytest.fixture(scope="module")
def ex():
    return dg.make_example()


def test_example_finds_every_planted_problem(ex):
    g = dg.describe(ex)
    found = codes(g)
    for want in [(None, "totals_row"), (None, "duplicate_rows"), ("district", "variants"), ("district", "spaces"),
                 ("income", "hidden_missing"), ("exam_score", "hidden_missing"), ("exam_score", "number_as_text"),
                 ("exam_date", "date_as_text"), ("exam_date", "future_dates"), ("distance_km", "outliers"),
                 ("age", "heaping"), ("school_year", "constant")]:
        assert want in found, want
    assert g.totals_rows == [len(ex) - 1]
    assert g.n_rows == len(ex)


def test_example_raises_no_false_alarms(ex):
    found = codes(dg.describe(ex))
    for col in ["gender", "study_hours", "region", "passed", "student_id"]:
        assert not {c for c in found if c[0] == col} - {(col, "skewed")}, col
    assert ("income", "outliers") not in found          # a long right tail is not an outlier problem
    assert (None, "redundant") not in found


def test_totals_row_is_left_out_of_the_numbers(ex):
    with_total = dg.describe(ex, drop_totals=False)["income"].stats["max"]
    without = dg.describe(ex)["income"].stats["max"]
    assert with_total > 10_000 and without < 1_000


def test_sentinel_shifts_the_mean_and_is_counted_missing(ex):
    c = dg.describe(ex)["income"]
    assert c.n_hidden == int((ex["income"] == -999).sum())
    clean, raw = c.stats["sentinel_shift"]
    assert raw < clean
    assert c.stats["min"] > 0                           # -999 is not a value


def test_mean_ci_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 3, 200)
    st = dg.describe(pd.DataFrame({"x": x}))["x"].stats
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    assert st["ci_low"] == pytest.approx(lo) and st["ci_high"] == pytest.approx(hi)


def test_percent_and_comma_numbers_are_parsed():
    df = pd.DataFrame({"p": ["47.2", "28.8", "64.10%", "1,200", "12"]})
    c = dg.describe(df)["p"]
    assert c.kind == "number as text"
    assert c.stats["max"] == 1200 and c.stats["min"] == 12


def test_spelling_variants_and_spaces():
    df = pd.DataFrame({"city": ["Kathmandu"] * 10 + ["kathmandu "] * 3 + ["KATHMANDU"] * 2 + ["Pokhara"] * 10})
    g = dg.describe(df)
    msg = [f.message for f in g.all_flags if f.code == "variants"][0]
    assert "written 3 ways" in msg and "15 rows" in msg
    assert ("city", "spaces") in codes(g)


def test_mixed_types_and_empty_and_mostly_missing():
    df = pd.DataFrame({"m": ["a", 1, "b", 2.5, "c", "d"], "e": [None] * 6, "h": [1, None, None, None, None, 2]})
    found = codes(dg.describe(df))
    assert ("m", "mixed_types") in found
    assert ("e", "empty") in found
    assert ("h", "mostly_missing") in found


def test_future_dates_use_today():
    df = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-06-01", "2030-01-01"])})
    assert ("d", "future_dates") in codes(dg.describe(df, today="2026-12-07"))
    assert ("d", "future_dates") not in codes(dg.describe(df, today="2031-01-01"))


def test_heaping_detected_but_not_on_smooth_counts():
    rng = np.random.default_rng(3)
    ages = rng.integers(20, 70, 2000).astype(float)
    ages[:700] = np.round(ages[:700] / 5) * 5
    assert ("age", "heaping") in codes(dg.describe(pd.DataFrame({"age": ages})))
    smooth = rng.poisson(15, 3000).astype(float)        # mode at 15, but no rounding
    assert ("n", "heaping") not in codes(dg.describe(pd.DataFrame({"n": smooth})))


def test_no_false_alarms_on_clean_random_data():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"a": rng.normal(0, 1, 500), "b": rng.uniform(0, 100, 500), "c": rng.choice(list("xyz"), 500),
                       "d": rng.integers(0, 2, 500), "e": pd.date_range("2025-01-01", periods=500, freq="D")})
    g = dg.describe(df, today="2026-12-07")
    assert [f for f in g.all_flags if f.severity in ("fix", "check")] == []


def test_duplicate_and_redundant_columns():
    x = np.random.default_rng(4).normal(160, 8, 50).round(1)
    df = pd.DataFrame({"x": x, "x_copy": x, "x_cm": x * 100 + 3})
    found = codes(dg.describe(df))
    assert (None, "duplicate_columns") in found
    assert (None, "redundant") in found


def test_to_frame_flags_and_reprs(ex):
    g = dg.describe(ex)
    t = g.to_frame()
    assert list(t.index) == list(ex.columns)
    assert {"type", "missing", "mean", "ci_low", "median"} <= set(t.columns)
    assert t.loc["exam_score", "type"] == "number as text"
    f = g.flags
    assert list(f.columns) == ["severity", "column", "check", "message", "rows"]
    assert f["severity"].iloc[0] == "fix"
    text, html = repr(g), g._repr_html_()
    assert "dataglance:" in text and "totals row" in text
    assert "<table>" in html and "<svg" in html and "&lt;" not in "".join(map(str, ex.columns))


def test_describe_accepts_series_and_column_subset(ex):
    assert dg.describe(ex["age"]).n_cols == 1
    assert dg.describe(ex, ["age", "income"]).n_cols == 2
    with pytest.raises(TypeError):
        dg.describe([1, 2, 3])


def test_edge_cases_do_not_crash():
    for df in [pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame({"a": [1]}),
               pd.DataFrame({"a": [np.nan, np.nan]}), pd.DataFrame({"a": [[1, 2], [3]]}),
               pd.DataFrame({"a": pd.Categorical(["x", "y", "x"])}),
               pd.DataFrame({"t": pd.to_datetime(["2026-01-01", "2026-01-02"]).tz_localize("Asia/Kathmandu")})]:
        repr(dg.describe(df))
        dg.describe(df)._repr_html_()
        dg.rows(df)
        dg.peek(df)


def test_duplicated_column_names_are_refused():
    with pytest.raises(ValueError):
        dg.describe(pd.DataFrame([[1, 2]], columns=["a", "a"]))


# ------------------------------------------------------------------ rows
@pytest.fixture()
def ten():
    return pd.DataFrame({"i": range(10), "v": [5, 3, 9, 1, 7, 2, 8, 4, 6, 0]}, index=list("abcdefghij"))


def test_middle(ten):
    assert list(dg.middle(ten, 2)["i"]) == [4, 5]
    assert list(dg.middle(ten, 3)["i"]) == [4, 5, 6]
    assert list(dg.middle(ten, 20)["i"]) == list(range(10))
    assert list(dg.middle(ten, 1, by="v")["v"]) == [5]            # the median value, not the middle position
    assert list(dg.middle(ten, 3, by="v")["v"]) == [4, 5, 6]
    assert dg.middle(ten["v"], 2).tolist() == [7, 2]


def test_at_spread_peek(ten):
    assert list(dg.at(ten, [0, 0.5, 1])["i"]) == [0, 5, 9]
    assert list(dg.at(ten, 0.5, n=3)["i"]) == [4, 5, 6]
    with pytest.raises(ValueError):
        dg.at(ten, 1.5)
    assert list(dg.spread(ten, 4)["i"]) == [0, 3, 6, 9]
    p = dg.peek(ten, 2)
    assert list(p.index.get_level_values(0)) == ["first", "first", "middle", "middle", "last", "last"]
    assert list(p["i"]) == [0, 1, 4, 5, 8, 9]


def test_rows_cover_everything_with_reasons(ex):
    r = dg.rows(ex)
    why = " | ".join(r["why"])
    for want in ["totals row", "exact duplicate", "-999 (a code", "'N/A' (a hidden", "far outlier in distance_km",
                 "latest exam_date", "stray spaces", "largest exam_score", "smallest income"]:
        assert want in why, want
    assert len(r) < 30
    assert r.loc[r["why"].str.contains("largest income"), "income"].iloc[0] < 1000   # not the totals row
    assert list(r.index) == sorted(r.index)


def test_rows_is_a_small_cover(ten):
    r = dg.rows(ten)
    assert set(r["why"].str.split("; ").explode()) == {"smallest i", "largest i", "smallest v", "largest v"}
    assert len(r) <= 4
    assert len(dg.rows(ten, n=1)) == 1


# ------------------------------------------------------------------ compare
def test_compare_finds_planted_differences(ex):
    c = dg.compare(ex, "region")
    diff = set(c.differences["column"])
    assert {"exam_score", "income", "distance_km", "passed"} <= diff
    assert not {"gender", "age", "study_hours"} & diff
    assert c.table.loc[c.table["column"] == "distance_km", "summary"].iloc[0].startswith("median")


def test_compare_false_alarm_rate_on_random_groups():
    rng = np.random.default_rng(11)
    hits = 0
    for _ in range(40):
        df = pd.DataFrame({"g": rng.choice(["a", "b"], 300), "x": rng.normal(0, 1, 300), "y": rng.exponential(1, 300),
                           "z": rng.choice(["p", "q", "r"], 300), "w": rng.normal(5, 2, 300)})
        hits += len(dg.compare(df, "g").differences) > 0
    assert hits <= 6                                   # family-wise rate near 5%


def test_compare_two_groups_effect_sign():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"g": ["a"] * 200 + ["b"] * 200, "x": np.r_[rng.normal(0, 1, 200), rng.normal(1, 1, 200)]})
    row = dg.compare(df, "g").table.iloc[0]
    assert row["effect"] == "g" and row["effect_size"] > 0.7 and row["p_adj"] < 1e-6


def test_compare_missingness_by_group():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 400)
    g = np.array(["hill"] * 200 + ["mountain"] * 200)
    x[200:][rng.random(200) < 0.5] = np.nan
    t = dg.compare(pd.DataFrame({"g": g, "x": x}), "g").differences
    assert "missingness" in set(t["what"])


def test_compare_errors_and_repr(ex):
    with pytest.raises(KeyError):
        dg.compare(ex, "nope")
    with pytest.raises(ValueError):
        dg.compare(ex, "school_year")
    c = dg.compare(ex, "gender")
    assert "[SAME]" in repr(c) and "<table>" in c._repr_html_()


def test_holm():
    assert np.allclose(_holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert np.isnan(_holm(np.array([np.nan, 0.5]))[0])


# ------------------------------------------------------------------ accessor and CLI
def test_accessor(ex):
    assert ex.glance.describe().n_cols == ex.shape[1]
    assert len(ex.glance.middle(3)) == 3
    assert len(ex.glance()) == 9
    assert "why" in ex.glance.rows(5).columns
    assert len(ex.glance.spread(4)) == 4
    assert len(ex.glance.at([0, 1])) == 2
    assert ex["age"].glance.describe().n_cols == 1
    assert len(ex["age"].glance.middle(2)) == 2
    assert ex.glance.compare("region").by == "region"


def test_cli(tmp_path, capsys):
    from dataglance.__main__ import main
    p = tmp_path / "x.csv"
    dg.make_example(200).to_csv(p, index=False)
    code = main([str(p), "--rows", "--middle", "2", "--by", "region"])
    out = capsys.readouterr().out
    assert code == 1 and "dataglance:" in out and "rows worth looking at" in out and "compare by" in out
    clean = tmp_path / "c.csv"
    pd.DataFrame({"a": np.arange(30), "b": np.linspace(0, 1, 30)}).to_csv(clean, index=False)
    assert main([str(clean)]) == 0


def test_counts_are_numbers_not_ids():
    rng = np.random.default_rng(9)
    pop = pd.Series(rng.choice(np.arange(5_000, 2_000_000), 75, replace=False), name="Total number of people")
    assert dg.infer_kind(pop) == "number"
    assert dg.infer_kind(pd.Series(rng.permutation(np.arange(2_000, 60_000, 700))[:75], name="roll_no")) == "id"


def test_real_census_shape():
    """The shape of Nepal's 2011 census district table: a 'Grand Total' row, trailing spaces, '64.10%' as text."""
    rng = np.random.default_rng(0)
    names = [f"District{i:02d} " for i in range(75)]
    pov = [f"{v:.2f}%" for v in rng.uniform(4, 64, 75)]
    pop = rng.integers(6_000, 1_800_000, 75)
    df = pd.DataFrame({"District": names + ["Grand Total"], "Total population": np.r_[pop, pop.sum()],
                       "Percentage of population in poverty": pov + [np.nan]})
    found = codes(dg.describe(df))
    assert (None, "totals_row") in found and ("District", "spaces") in found
    assert ("Percentage of population in poverty", "number_as_text") in found
    assert dg.describe(df)["Total population"].kind == "number"


def test_nepali_missing_words_and_total():
    df = pd.DataFrame({"जिल्ला": ["काठमाडौं", "ललितपुर", "भक्तपुर", "कास्की", "जम्मा"],
                       "जनसंख्या": ["१७४४२४०", "नभएको", "304651", "४९२०९८", np.nan], "n": [3.0, 4.0, 5.0, 6.0, 18.0]})
    g = dg.describe(df)
    assert g["जनसंख्या"].n_hidden == 1
    assert g.totals_rows == [4]
    assert g["जनसंख्या"].kind == "number as text" and g["जनसंख्या"].stats["max"] == 1744240

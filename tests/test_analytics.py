import numpy as np
import pandas as pd
import pytest

from waferscope.analytics import spc, variation, yields
from waferscope.data.synthetic_fab import TOOLS

STEPS = tuple(TOOLS)


# --- yield ---


def test_yield_models_agree_in_their_limits():
    assert yields.poisson_yield(2.0, 0.5) == pytest.approx(np.exp(-1))
    assert yields.negative_binomial_yield(2.0, 0.5, 1e7) == pytest.approx(np.exp(-1), abs=1e-6)
    assert yields.murphy_yield(1.0, 1e-9) == pytest.approx(1)
    assert yields.murphy_yield(1.0, 1.0) == pytest.approx((1 - np.exp(-1)) ** 2)
    # Clustering helps yield when the defect density is the same.
    assert yields.negative_binomial_yield(1, 1, 0.5) > yields.poisson_yield(1, 1)


def test_windowed_yield_by_hand():
    m = np.ones((4, 4), int)
    m[0, 0] = 2
    assert yields.windowed_yield([m], (1, 2, 4))["yield"].tolist() == [15 / 16, 3 / 4, 0]


def test_window_fit_recovers_random_and_clustered_failures():
    rng = np.random.default_rng(0)
    random = [np.where(rng.random((60, 60)) < 0.05, 2, 1) for _ in range(40)]
    fit = yields.fit_yield_models(yields.windowed_yield(random))
    assert fit["poisson"]["density"] == pytest.approx(-np.log(0.95), rel=0.05)
    assert fit["negative_binomial"]["alpha"] > 10
    rates = rng.gamma(0.5, 0.1, 40)
    clustered = [np.where(rng.random((60, 60)) < min(r, 0.95), 2, 1) for r in rates]
    fit = yields.fit_yield_models(yields.windowed_yield(clustered))
    assert fit["negative_binomial"]["alpha"] < 2
    assert fit["negative_binomial"]["rmse"] < fit["poisson"]["rmse"]


def test_pareto_books_every_failed_die_once(fab):
    table = yields.loss_pareto(fab.wafers)
    assert table["lost_dies"].sum() == pytest.approx(fab.wafers["failed"].sum())
    assert table["cumulative_pct"].iloc[-1] == pytest.approx(100)
    with pytest.raises(ValueError):
        yields.loss_pareto(fab.wafers[fab.wafers["label"] != "none"])


# --- SPC ---


def test_c4_matches_published_table():
    assert [round(spc.c4(n), 4) for n in (2, 5, 10, 25)] == [0.7979, 0.9400, 0.9727, 0.9896]


def test_xbar_limits_match_textbook_factors():
    x = np.random.default_rng(1).normal(10, 2, (30, 5))
    xbar, s = spc.xbar_s(x)
    s_bar = x.std(axis=1, ddof=1).mean()
    assert xbar.ucl[0] - xbar.centre == pytest.approx(1.427 * s_bar, rel=1e-3)  # A3, n=5
    assert s.ucl[0] == pytest.approx(2.089 * s_bar, rel=1e-3)  # B4, n=5
    assert s.lcl[0] == 0


@pytest.mark.parametrize(
    "z, index, rule",
    [
        ([0, 0, 3.5], 2, 1),
        ([0.5] * 9, 8, 2),
        ([0, 0.1, 0.2, 0.3, 0.4, 0.5], 5, 3),
        ([2.5, 0, 2.5], 2, 5),
        ([1.5, 1.5, 0, 1.5, 1.5], 4, 6),
    ],
)
def test_each_run_rule_fires(z, index, rule):
    assert rule in spc.run_rules(np.array(z, float), 0, 1).get(index, [])


def test_rules_need_the_same_side():
    assert spc.run_rules(np.array([2.5, 0, -2.5]), 0, 1) == {}
    assert spc.run_rules(np.array([0.5] * 8), 0, 1) == {}


def test_false_alarm_rate_of_rule_one():
    z = np.random.default_rng(0).normal(size=200_000)
    rate = len(spc.run_rules(z, 0, 1, rules=(1,))) / len(z)
    assert rate == pytest.approx(0.0027, abs=0.0005)


def test_ewma_finds_a_small_shift():
    x = np.random.default_rng(4).normal(0, 1, 120)
    x[60:] += 1.2
    flagged = spc.ewma(x, baseline=60).flagged
    assert any(60 <= i <= 80 for i in flagged)


def test_laney_limits_widen_only_with_overdispersion():
    rng = np.random.default_rng(0)
    total = np.full(400, 5000)
    _, ratio = spc.p_chart(rng.binomial(total, 0.05), total)
    assert ratio == pytest.approx(1, abs=0.12)
    p = np.clip(rng.normal(0.05, 0.02, 400), 0.001, 1)
    chart, ratio = spc.p_chart(rng.binomial(total, p), total)
    plain, _ = spc.p_chart(rng.binomial(total, p), total, laney=False)
    assert ratio > 4 and len(chart.flagged) < len(plain.flagged)


def test_capability_by_simulation():
    x = np.random.default_rng(2).normal(10, 1, (2000, 10))
    r = spc.capability(x, 7, 16)
    assert r["cp"] == pytest.approx(1.5, rel=0.02)
    assert r["cpk"] == pytest.approx(1.0, rel=0.02)
    assert r["expected_ppm"] == pytest.approx(1350, rel=0.1)


def test_spc_rejects_bad_input():
    for call in (
        lambda: spc.xbar_s(np.ones(5)),
        lambda: spc.individuals([1.0]),
        lambda: spc.individuals([1.0, 1.0, 1.0]),
        lambda: spc.ewma([1, 2, 3], lam=0),
        lambda: spc.p_chart([5], [2]),
        lambda: spc.capability(np.ones((2, 2)), 2, 1),
    ):
        with pytest.raises(ValueError):
            call()


# --- variation ---


def test_variance_components_recover_known_values():
    rng = np.random.default_rng(0)
    lots, wafers, sites = 300, 6, 5
    value = (
        rng.normal(0, 3, (lots, 1, 1))
        + rng.normal(0, 2, (lots, wafers, 1))
        + rng.normal(0, 1, (lots, wafers, sites))
    )
    index = pd.MultiIndex.from_product([range(lots), range(wafers), range(sites)])
    frame = pd.DataFrame({"lot": index.get_level_values(0), "value": value.ravel()})
    frame["wafer_id"] = [f"{a}-{b}" for a, b, _ in index]
    out = variation.variance_components(frame).set_index("source")["sigma"]
    assert out.tolist() == pytest.approx([3, 2, 1], rel=0.08)
    with pytest.raises(ValueError):
        variation.variance_components(frame.iloc[:-1])


def test_benjamini_hochberg_by_hand():
    q = variation.benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.5])


def _lots(fab, pattern):
    lots = variation.lot_table(fab.wafers, STEPS)
    lots[pattern] = variation.class_rate(fab.wafers, pattern)
    return lots


def test_confounded_tool_is_cleared_and_true_tool_found(fab):
    table = variation.tool_commonality(_lots(fab, "Edge-Ring"), "Edge-Ring", STEPS)
    by_step = table.set_index("step")
    assert by_step.loc["litho", "p_one_factor"] < 0.05  # looks guilty on its own
    assert by_step.loc["litho", "p_adjusted_model"] > 0.2  # cleared after adjustment
    assert table.iloc[0]["step"] == "etch" and table.iloc[0]["worst_tool"] == "ETCH-3"
    assert by_step.loc["etch", "p_adjusted_model"] < 0.05


def test_always_on_scratch_tool_is_found(fab):
    top = variation.tool_commonality(_lots(fab, "Scratch"), "Scratch", STEPS).iloc[0]
    assert top["worst_tool"] == "CMP-1" and top["q_adjusted_model"] < 0.01


def test_permutation_p_values_are_uniform_without_an_effect(fab):
    lots = variation.lot_table(fab.wafers, STEPS)
    rng = np.random.default_rng(0)
    p = []
    for i in range(60):
        lots["noise"] = rng.normal(size=len(lots))
        table = variation.tool_commonality(lots, "noise", STEPS, n_perm=199, seed=i)
        p.extend(table["p_adjusted_model"])
    assert np.mean(np.array(p) < 0.1) == pytest.approx(0.1, abs=0.06)


def test_split_lots_and_constant_response(fab):
    lots = variation.lot_table(fab.wafers, STEPS)
    lots["flat"] = 1.0
    assert (variation.tool_commonality(lots, "flat", STEPS, n_perm=50)["p_one_factor"] == 1).all()
    mixed = fab.wafers.copy()
    mixed.loc[0, "etch"] = "ETCH-9"
    with pytest.raises(ValueError, match="split over tools"):
        variation.lot_table(mixed, STEPS)


def test_cramers_v_limits():
    a = pd.Series(list("xyxy") * 10)
    assert variation.cramers_v(a, a) == pytest.approx(1)
    assert variation.cramers_v(a, pd.Series(list("ppqq") * 10)) == pytest.approx(0)
    assert variation.cramers_v(a, pd.Series(["p"] * 40)) == 0

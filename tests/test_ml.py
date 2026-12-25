import numpy as np
import pytest
from sklearn.metrics import f1_score

from waferscope.data.synthetic_wafers import generate_corpus, generate_wafer
from waferscope.ml.features import FEATURE_NAMES, extract_features, feature_matrix
from waferscope.ml.train import (
    candidate_models,
    coverage_curve,
    evaluate,
    lot_split,
    nearest_wafers,
)

F = {name: i for i, name in enumerate(FEATURE_NAMES)}


def test_features_are_finite_and_named():
    maps = [np.ones((26, 26)), np.full((26, 26), 2), np.array([[1]]), np.array([[2, 1]])]
    x = feature_matrix(maps)
    assert x.shape == (4, len(FEATURE_NAMES)) and np.isfinite(x).all()
    assert feature_matrix([]).shape == (0, len(FEATURE_NAMES))


def test_all_pass_and_all_fail_wafers():
    assert extract_features(np.ones((30, 30)))[F["fail_fraction"]] == 0
    full = extract_features(np.full((30, 30), 2))
    assert full[F["fail_fraction"]] == 1 and full[F["cluster_share"]] == 1


def test_rotation_barely_changes_rotation_invariant_features():
    wafer = generate_wafer("Edge-Loc", np.random.default_rng(2), (40, 40))
    a, b = extract_features(wafer), extract_features(np.rot90(wafer))
    names = [n for n in FEATURE_NAMES if n.startswith(("ring", "edge_sector", "cluster"))]
    index = [F[n] for n in names]
    np.testing.assert_allclose(a[index], b[index], atol=1e-5)


def test_line_is_more_eccentric_than_blob():
    line, blob = np.ones((41, 41)), np.ones((41, 41))
    line[20, 8:33] = 2
    blob[18:23, 18:23] = 2
    a, b = extract_features(line), extract_features(blob)
    assert a[F["cluster_eccentricity"]] > 0.95 > 0.3 > b[F["cluster_eccentricity"]]


def test_lot_split_never_shares_a_lot():
    lots = np.repeat(np.arange(40), 5)
    split = lot_split(lots, seed=3)
    assert not set(lots[split.train]) & set(lots[split.test])
    assert len(split.train) + len(split.test) == len(lots)


def test_evaluate_matches_sklearn_and_hand_count():
    y = np.array(["Loc", "Loc", "none", "none", "none", "Donut"])
    p = np.array(["Loc", "none", "none", "none", "Loc", "Donut"])
    r = evaluate(y, p, np.array(list("aabbcc")), n_boot=50)
    assert r["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["per_class"]["Loc"]["recall"] == 0.5
    assert np.sum(r["confusion_matrix"]) == 6
    assert r["macro_f1_ci95"][0] <= r["macro_f1"] <= r["macro_f1_ci95"][1]


def test_coverage_curve_limits():
    proba = np.array([[0.9, 0.1], [0.6, 0.4]])
    rows = coverage_curve(np.array(["a", "b"]), proba, np.array(["a", "b"]), [0.0, 0.8, 0.95])
    assert [r["coverage"] for r in rows] == [1.0, 0.5, 0.0]
    assert [r["accuracy"] for r in rows] == [0.5, 1.0, None]


def test_model_beats_majority_baseline_on_unseen_lots():
    maps, y, lots = generate_corpus(8, 4, seed=11)
    x, split = feature_matrix(maps), lot_split(lots)
    scores = {}
    for name in ("majority_class", "random_forest"):
        model = candidate_models(n_jobs=1)[name].fit(x[split.train], y[split.train])
        scores[name] = f1_score(y[split.test], model.predict(x[split.test]), average="macro")
    assert scores["random_forest"] > 0.7 > 0.2 > scores["majority_class"]


def test_nearest_wafers_finds_the_duplicate():
    x = np.random.default_rng(0).normal(size=(30, 5))
    x[17] = x[4]
    result = nearest_wafers(x, 4, 3)
    assert result[0] == 17 and 4 not in result

import numpy as np
import pytest

from waferscope.data.synthetic_fab import ETCH_DRIFT_START, generate_fab
from waferscope.data.synthetic_wafers import failure_field, generate_corpus, generate_wafer
from waferscope.wafer import (
    ALL_CLASSES,
    FAIL,
    NO_DIE,
    die_counts,
    unit_coordinates,
    validate_map,
    wafer_yield,
)


def test_yield_counts_only_real_dies():
    wafer = np.array([[0, 1, 0], [1, 2, 1], [0, 1, 0]])
    assert die_counts(wafer) == (5, 1)
    assert wafer_yield(wafer) == pytest.approx(0.8)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((3, 3)),
        np.array([1, 2]),
        np.array([[1, 3]]),
        np.empty((0, 3)),
        np.array([[1, np.nan]]),
    ],
)
def test_invalid_maps_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_map(bad)


@pytest.mark.parametrize("pattern", ALL_CLASSES)
def test_every_pattern_gives_a_valid_wafer(pattern):
    validate_map(generate_wafer(pattern, np.random.default_rng(1)))


def test_unknown_pattern_is_rejected():
    with pytest.raises(ValueError, match="unknown pattern"):
        failure_field("Swirl", (20, 20), np.random.default_rng(0))


def _rates(pattern):
    rng = np.random.default_rng(3)
    xx, yy = unit_coordinates((40, 40))
    r = np.hypot(xx, yy)
    inner = outer = 0.0
    for _ in range(20):
        wafer = generate_wafer(pattern, rng, (40, 40), background=0.03)
        inner += (wafer[r < 0.25] == FAIL).mean() / 20
        outer += (wafer[(r > 0.92) & (wafer != NO_DIE)] == FAIL).mean() / 20
    return inner, outer


def test_patterns_fail_where_they_should():
    inner, outer = _rates("Center")
    assert inner > 5 * outer
    inner, outer = _rates("Edge-Ring")
    assert outer > 5 * inner


def test_generation_is_reproducible():
    first, second = generate_corpus(2, 2, seed=5), generate_corpus(2, 2, seed=5)
    assert all(np.array_equal(a, b) for a, b in zip(first[0], second[0], strict=True))
    a, b = generate_fab(6, 3, seed=9), generate_fab(6, 3, seed=9)
    assert a.wafers.equals(b.wafers) and a.metrology.equals(b.metrology)


def test_fab_tables_are_consistent(fab):
    w = fab.wafers
    assert len(w) == len(fab.maps) == w["wafer_id"].nunique()
    assert [die_counts(m) for m in fab.maps] == list(zip(w["dies"], w["failed"], strict=True))
    assert set(fab.metrology["wafer_id"]) == set(w["wafer_id"])


def test_planted_etch_drift_is_present(fab):
    etch = fab.metrology.query("parameter == 'etch_depth_nm' and tool == 'ETCH-3'")
    early = etch.loc[etch["lot_index"] < ETCH_DRIFT_START, "value"].mean()
    late = etch.loc[etch["lot_index"] >= ETCH_DRIFT_START, "value"].mean()
    assert late - early > 3

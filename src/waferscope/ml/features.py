"""Hand-crafted wafer map features.

The families follow the approach of Wu, Jang and Chen (IEEE Trans. Semicond. Manuf., 2015):
regional failure density, Radon-style projections and geometry of the largest failure cluster.
All are computed in unit-disc coordinates, so maps with different die grids are comparable.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage

from waferscope.wafer import FAIL, NO_DIE, unit_coordinates, validate_map

N_RINGS = 10
N_SECTORS = 12
N_ANGLES = 18
N_OFFSETS = 15
_EIGHT = np.ones((3, 3), dtype=int)

FEATURE_NAMES: tuple[str, ...] = (
    "fail_fraction",
    *(f"ring_{i}" for i in range(N_RINGS)),
    *(f"edge_sector_rank_{i}" for i in range(N_SECTORS)),
    *(f"radon_mean_{i}" for i in range(N_OFFSETS)),
    *(f"radon_std_{i}" for i in range(N_OFFSETS)),
    "radon_peak",
    "cluster_area",
    "cluster_share",
    "cluster_major",
    "cluster_minor",
    "cluster_eccentricity",
    "cluster_fill",
    "cluster_radius",
    "cluster_count",
    "neighbour_excess",
)


@lru_cache(maxsize=1024)
def _grid(shape: tuple[int, int]):
    """Bin indices that depend only on the grid shape."""
    xx, yy = unit_coordinates(shape)
    r = np.hypot(xx, yy)
    ring = np.minimum((r * N_RINGS).astype(int), N_RINGS - 1)
    sector = ((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS
    angles = np.arange(N_ANGLES) * np.pi / N_ANGLES
    offset = xx[None] * np.cos(angles)[:, None, None] + yy[None] * np.sin(angles)[:, None, None]
    offset_bin = np.clip(((offset + 1) / 2 * N_OFFSETS).astype(int), 0, N_OFFSETS - 1)
    offset_bin += np.arange(N_ANGLES)[:, None, None] * N_OFFSETS
    return ring, sector, r, offset_bin


def _rate(bins: np.ndarray, fail: np.ndarray, n: int) -> np.ndarray:
    """Failure rate in each bin; empty bins give 0."""
    total = np.bincount(bins, minlength=n)
    failed = np.bincount(bins[fail], minlength=n)
    return np.divide(failed, total, out=np.zeros(n), where=total > 0)


def _cluster_features(fail: np.ndarray, die: np.ndarray) -> list[float]:
    n_die, n_fail = int(die.sum()), int(fail.sum())
    if n_fail == 0:
        return [0.0] * 9
    labels, count = ndimage.label(fail, structure=_EIGHT)
    sizes = np.bincount(labels.ravel())[1:]
    ys, xs = np.nonzero(labels == int(np.argmax(sizes)) + 1)
    area = len(ys)
    xx, yy = unit_coordinates(fail.shape)
    x, y = xx[ys, xs], yy[ys, xs]
    # Principal axes of the cluster. The added term is the variance of one uniform die cell.
    cell = np.diag([(2 / fail.shape[1]) ** 2, (2 / fail.shape[0]) ** 2]) / 12
    cov = (np.cov(x, y, bias=True) if area > 1 else np.zeros((2, 2))) + cell
    minor, major = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0))
    box = (np.ptp(ys) + 1) * (np.ptp(xs) + 1)

    # Join count: do failures sit next to each other more often than chance predicts?
    pairs = joined = 0
    for a, b, da, db in (
        (fail[1:], fail[:-1], die[1:], die[:-1]),
        (fail[:, 1:], fail[:, :-1], die[:, 1:], die[:, :-1]),
    ):
        pairs += int((da & db).sum())
        joined += int((a & b).sum())
    p = n_fail / n_die
    excess = joined / pairs - p**2 if pairs else 0.0
    return [
        area / n_die,
        area / n_fail,
        float(major),
        float(minor),
        float(np.sqrt(max(0.0, 1 - (minor / major) ** 2))),
        area / box,
        float(np.hypot(x.mean(), y.mean())),
        count / n_die,
        excess,
    ]


def extract_features(wafer_map: np.ndarray) -> np.ndarray:
    """Feature vector for one wafer, in the order of ``FEATURE_NAMES``."""
    wafer = validate_map(wafer_map)
    die, fail = wafer != NO_DIE, wafer == FAIL
    ring, sector, r, offset_bin = _grid(wafer.shape)
    fail_on_die = fail[die]

    rings = _rate(ring[die], fail_on_die, N_RINGS)
    edge = die & (r > 0.8)
    # Sorting sector rates discards the orientation: a pattern at 3 or 9 o'clock looks the same.
    sectors = np.sort(_rate(sector[edge], fail[edge], N_SECTORS))[::-1]
    bins = offset_bin[:, die]
    radon = _rate(bins.ravel(), np.tile(fail_on_die, N_ANGLES), N_ANGLES * N_OFFSETS)
    radon = radon.reshape(N_ANGLES, N_OFFSETS)
    return np.array(
        [
            fail_on_die.mean(),
            *rings,
            *sectors,
            *radon.mean(axis=0),
            *radon.std(axis=0),
            radon[:, 1:-1].max(),
            *_cluster_features(fail, die),
        ],
        dtype=np.float32,
    )


def feature_matrix(maps: list[np.ndarray], n_jobs: int = 1) -> np.ndarray:
    """Stack feature vectors for many wafers."""
    if not maps:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    if n_jobs == 1:
        return np.stack([extract_features(m) for m in maps])
    from joblib import Parallel, delayed

    chunks = [maps[i : i + 1000] for i in range(0, len(maps), 1000)]
    return np.vstack(Parallel(n_jobs=n_jobs)(delayed(feature_matrix)(c) for c in chunks))

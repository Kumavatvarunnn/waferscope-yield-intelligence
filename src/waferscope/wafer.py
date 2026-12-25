"""Wafer map conventions and coordinate helpers.

A wafer map is a 2-D ``uint8`` array using the WM-811K encoding:
0 = no die at this position, 1 = die passed, 2 = die failed.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

NO_DIE, PASS, FAIL = 0, 1, 2

DEFECT_CLASSES = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
)
NONE_CLASS = "none"
ALL_CLASSES = (*DEFECT_CLASSES, NONE_CLASS)


def validate_map(wafer_map: np.ndarray) -> np.ndarray:
    """Return the map as ``uint8`` or raise ``ValueError`` if it breaks the convention."""
    arr = np.asarray(wafer_map)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"wafer map must be a non-empty 2-D array, got shape {arr.shape}")
    if not np.isin(arr, (NO_DIE, PASS, FAIL)).all():
        raise ValueError("wafer map may only contain 0 (no die), 1 (pass) and 2 (fail)")
    if not (arr != NO_DIE).any():
        raise ValueError("wafer map contains no dies")
    return arr.astype(np.uint8, copy=False)


@lru_cache(maxsize=1024)
def unit_coordinates(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Die-centre coordinates scaled so the wafer edge is at radius of about 1.

    Dies are rectangular, so rows and columns are scaled separately. This removes most of the
    dependence on die size and lets maps with different grids share one feature definition.
    """
    rows, cols = shape
    y = (np.arange(rows) + 0.5) / rows * 2 - 1
    x = (np.arange(cols) + 0.5) / cols * 2 - 1
    xx, yy = np.meshgrid(x, y)
    xx.setflags(write=False)
    yy.setflags(write=False)
    return xx, yy


def disc_mask(rows: int, cols: int) -> np.ndarray:
    """Positions whose die centre lies on a circular wafer."""
    xx, yy = unit_coordinates((rows, cols))
    return xx**2 + yy**2 <= 1.0


def die_counts(wafer_map: np.ndarray) -> tuple[int, int]:
    """Return ``(total dies, failed dies)``."""
    return int(np.count_nonzero(wafer_map)), int(np.count_nonzero(wafer_map == FAIL))


def wafer_yield(wafer_map: np.ndarray) -> float:
    """Fraction of dies that passed."""
    total, failed = die_counts(wafer_map)
    if total == 0:
        raise ValueError("wafer map contains no dies")
    return 1 - failed / total

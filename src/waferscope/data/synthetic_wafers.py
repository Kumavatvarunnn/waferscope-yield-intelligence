"""Synthetic wafer maps that imitate the nine WM-811K label categories.

Each pattern is a spatial field of die-failure probability, sampled with independent
Bernoulli draws. The shapes follow the textbook descriptions of the patterns. They are NOT
fitted to WM-811K, so accuracy measured on them says nothing about accuracy on real wafers.
"""

from __future__ import annotations

import numpy as np

from waferscope.wafer import (
    ALL_CLASSES,
    FAIL,
    NO_DIE,
    NONE_CLASS,
    PASS,
    disc_mask,
    unit_coordinates,
)


def _angle_distance(theta: np.ndarray, centre: float) -> np.ndarray:
    return np.abs((theta - centre + np.pi) % (2 * np.pi) - np.pi)


def failure_field(
    pattern: str,
    shape: tuple[int, int],
    rng: np.random.Generator,
    severity: float = 1.0,
    background: float | None = None,
) -> np.ndarray:
    """Per-die failure probability for one wafer.

    ``severity`` scales the strength of the systematic pattern (1 = clearly visible).
    ``background`` is the random failure probability away from the pattern.
    """
    xx, yy = unit_coordinates(shape)
    r = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    base = rng.uniform(0.02, 0.10) if background is None else background
    peak = float(np.clip(rng.uniform(0.65, 0.95) * severity, 0, 0.98))
    signal = np.zeros(shape)

    if pattern == NONE_CLASS:
        pass
    elif pattern == "Center":
        cx, cy = rng.normal(0, 0.06, 2)
        width = rng.uniform(0.18, 0.32)
        signal = peak * np.exp(-0.5 * (np.hypot(xx - cx, yy - cy) / width) ** 2)
    elif pattern == "Donut":
        radius, width = rng.uniform(0.38, 0.58), rng.uniform(0.09, 0.15)
        cx, cy = rng.normal(0, 0.06, 2)
        signal = peak * np.exp(-0.5 * ((np.hypot(xx - cx, yy - cy) - radius) / width) ** 2)
    elif pattern == "Edge-Ring":
        width = rng.uniform(0.06, 0.12)
        gap = _angle_distance(theta, rng.uniform(-np.pi, np.pi)) < rng.uniform(0, 0.5)
        signal = peak * np.exp(-0.5 * ((r - 0.97) / width) ** 2) * np.where(gap, 0.3, 1.0)
    elif pattern == "Edge-Loc":
        arc = _angle_distance(theta, rng.uniform(-np.pi, np.pi)) / rng.uniform(0.22, 0.6)
        radial = (r - 0.92) / rng.uniform(0.08, 0.16)
        signal = peak * np.exp(-0.5 * (arc**4 + radial**2))
    elif pattern == "Loc":
        rho, phi = rng.uniform(0.3, 0.68), rng.uniform(-np.pi, np.pi)
        a, b = rng.uniform(0.09, 0.2, 2)
        dx, dy = xx - rho * np.cos(phi), yy - rho * np.sin(phi)
        signal = peak * np.exp(-0.5 * ((dx / a) ** 2 + (dy / b) ** 2))
    elif pattern == "Near-full":
        signal = np.full(shape, rng.uniform(0.82, 0.98) * min(severity, 1.0))
    elif pattern == "Random":
        signal = np.full(shape, rng.uniform(0.25, 0.5) * min(severity, 1.5))
    elif pattern == "Scratch":
        # A gently curved line one to two dies wide.
        length, phi = rng.uniform(0.7, 1.5), rng.uniform(-np.pi, np.pi)
        cx, cy = rng.uniform(-0.3, 0.3, 2)
        along = (xx - cx) * np.cos(phi) + (yy - cy) * np.sin(phi)
        across = -(xx - cx) * np.sin(phi) + (yy - cy) * np.cos(phi)
        across = across - rng.uniform(-0.35, 0.35) * along**2
        half_width = rng.uniform(1.0, 1.7) / max(shape)
        signal = np.where((np.abs(along) < length / 2) & (np.abs(across) < half_width), peak, 0.0)
    else:
        raise ValueError(f"unknown pattern {pattern!r}; expected one of {ALL_CLASSES}")

    # Independent failure mechanisms combine as 1 - (1 - p1)(1 - p2).
    return np.clip(1 - (1 - base) * (1 - signal), 0, 1)


def generate_wafer(
    pattern: str,
    rng: np.random.Generator,
    shape: tuple[int, int] | None = None,
    severity: float = 1.0,
    background: float | None = None,
) -> np.ndarray:
    """Draw one synthetic wafer map in WM-811K encoding."""
    if shape is None:
        shape = (int(rng.integers(26, 54)), int(rng.integers(26, 54)))
    prob = failure_field(pattern, shape, rng, severity, background)
    wafer = np.where(rng.random(shape) < prob, FAIL, PASS).astype(np.uint8)
    wafer[~disc_mask(*shape)] = NO_DIE
    return wafer


def generate_corpus(
    lots_per_class: int = 25, wafers_per_lot: int = 5, seed: int = 7
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Balanced labelled corpus for training the demo classifier.

    Wafers in a lot share a die grid and severity, so splitting by lot matters here for the
    same reason it matters on real data. Returns ``(maps, labels, lot ids)``.
    """
    rng = np.random.default_rng(seed)
    maps, labels, lots = [], [], []
    for pattern in ALL_CLASSES:
        for k in range(lots_per_class):
            shape = (int(rng.integers(26, 54)), int(rng.integers(26, 54)))
            severity = rng.uniform(0.55, 1.1)
            for _ in range(wafers_per_lot):
                maps.append(generate_wafer(pattern, rng, shape, severity))
                labels.append(pattern)
                lots.append(f"TRAIN-{pattern}-{k:03d}")
    return maps, np.array(labels), np.array(lots)

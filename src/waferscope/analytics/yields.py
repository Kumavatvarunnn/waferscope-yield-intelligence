"""Yield models, spatial clustering and yield-loss Pareto."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from waferscope.wafer import FAIL, NO_DIE, NONE_CLASS


def poisson_yield(area: np.ndarray | float, density: float) -> np.ndarray | float:
    """Y = exp(-A D): defects land independently and any one kills the die."""
    return np.exp(-np.asarray(area) * density)


def murphy_yield(area: np.ndarray | float, density: float) -> np.ndarray | float:
    """Murphy's model: defect density varies between wafers with a triangular distribution."""
    ad = np.asarray(area, dtype=float) * density
    safe = np.where(ad > 0, ad, 1.0)
    return np.where(ad > 0, (-np.expm1(-safe) / safe) ** 2, 1.0)


def negative_binomial_yield(
    area: np.ndarray | float, density: float, alpha: float
) -> np.ndarray | float:
    """Y = (1 + A D / alpha)^-alpha. Small ``alpha`` means strong clustering."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    return (1 + np.asarray(area) * density / alpha) ** (-alpha)


def windowed_yield(maps: list[np.ndarray], sizes=(1, 2, 3, 4, 5, 6)) -> pd.DataFrame:
    """Yield of imaginary larger dies made from ``s x s`` blocks of real dies.

    A block passes only if every die in it passes. Watching how yield falls with block area
    separates clustered loss from random loss, which a single average yield cannot do.
    Only blocks lying completely on the wafer are counted.
    """
    rows = []
    for s in sizes:
        good = total = 0
        for m in maps:
            r, c = (m.shape[0] // s) * s, (m.shape[1] // s) * s
            if r == 0 or c == 0:
                continue
            blocks = m[:r, :c].reshape(r // s, s, c // s, s)
            full = (blocks != NO_DIE).all(axis=(1, 3))
            total += int(full.sum())
            good += int((full & ~(blocks == FAIL).any(axis=(1, 3))).sum())
        if total:
            rows.append({"block": s, "area": s * s, "blocks": total, "yield": good / total})
    return pd.DataFrame(rows)


def fit_yield_models(windows: pd.DataFrame) -> dict:
    """Fit Poisson, Murphy and negative binomial models to windowed yield.

    Area is in units of one die, so ``density`` is fatal defects per die area. The fit is
    unweighted least squares on yield. It is descriptive: block sizes reuse the same dies.
    """
    area, observed = windows["area"].to_numpy(float), windows["yield"].to_numpy(float)
    if len(area) < 3:
        raise ValueError("need at least three block sizes to compare yield models")
    start = max(-np.log(np.clip(observed[0], 1e-6, 1 - 1e-6)) / area[0], 1e-6)
    models = {
        "poisson": (lambda p: poisson_yield(area, np.exp(p[0])), [np.log(start)]),
        "murphy": (lambda p: murphy_yield(area, np.exp(p[0])), [np.log(start)]),
        "negative_binomial": (
            lambda p: negative_binomial_yield(area, np.exp(p[0]), np.exp(p[1])),
            [np.log(start), 0.0],
        ),
    }
    result = {}
    for name, (predict, x0) in models.items():
        bounds = [(np.log(1e-8), np.log(50.0)), (np.log(1e-3), np.log(1e3))][: len(x0)]
        fit = minimize(
            lambda p, f=predict: float(np.mean((f(p) - observed) ** 2)) * 1e4,
            x0,
            bounds=bounds,
            method="L-BFGS-B",
        )
        result[name] = {
            "density": float(np.exp(fit.x[0])),
            "alpha": float(np.exp(fit.x[1])) if len(x0) == 2 else None,
            "rmse": float(np.sqrt(np.mean((predict(fit.x) - observed) ** 2))),
            "fitted": np.asarray(predict(fit.x)).tolist(),
        }
    return result


def loss_pareto(wafers: pd.DataFrame, class_column: str = "label") -> pd.DataFrame:
    """Split failed dies into a baseline and an excess attributed to each pattern class.

    The baseline is the average die-failure rate of wafers with no pattern. For a patterned
    wafer, failures above that rate are booked to its pattern. This is accounting, not proof:
    it assumes that the background would have been the same without the pattern.
    """
    none = wafers[wafers[class_column] == NONE_CLASS]
    if none.empty:
        raise ValueError("cannot estimate baseline loss without pattern-free wafers")
    baseline = none["failed"].sum() / none["dies"].sum()
    grouped = wafers.groupby(class_column).agg(
        wafers=("failed", "size"), failed=("failed", "sum"), dies=("dies", "sum")
    )
    grouped["lost_dies"] = grouped["failed"] - baseline * grouped["dies"]
    patterns = grouped.drop(index=NONE_CLASS).astype(float)
    background = grouped["failed"].sum() - patterns["lost_dies"].sum()
    patterns.loc["Baseline (no pattern)"] = {
        "wafers": len(wafers),
        "failed": background,
        "dies": grouped["dies"].sum(),
        "lost_dies": background,
    }
    out = patterns.sort_values("lost_dies", ascending=False).astype({"wafers": int})
    out["yield_loss_pct"] = 100 * out["lost_dies"] / wafers["dies"].sum()
    out["share_pct"] = 100 * out["lost_dies"] / wafers["failed"].sum()
    out["cumulative_pct"] = out["share_pct"].cumsum()
    return out.rename_axis("source").reset_index()

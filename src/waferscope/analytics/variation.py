"""Process variation: variance components and tool commonality.

Everything here measures ASSOCIATION. The output ranks suspects for an engineer to test. It
does not establish a root cause, and the wording in the app follows that rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def variance_components(metrology: pd.DataFrame) -> pd.DataFrame:
    """Split variance into lot-to-lot, wafer-to-wafer and within-wafer parts.

    Uses the expected mean squares of a balanced nested random-effects ANOVA. A negative
    estimate means the component cannot be told apart from zero and is reported as 0.
    """
    sizes = metrology.groupby(["lot", "wafer_id"]).size()
    per_lot = sizes.groupby(level="lot").size()
    if sizes.nunique() != 1 or per_lot.nunique() != 1:
        raise ValueError("variance components need the same wafers per lot and sites per wafer")
    a, b, n = len(per_lot), int(per_lot.iloc[0]), int(sizes.iloc[0])
    if min(a, b, n) < 2:
        raise ValueError("need at least 2 lots, 2 wafers per lot and 2 sites per wafer")
    wafer_mean = metrology.groupby(["lot", "wafer_id"])["value"].mean()
    lot_mean = wafer_mean.groupby(level="lot").mean()
    ms_lot = b * n * ((lot_mean - lot_mean.mean()) ** 2).sum() / (a - 1)
    by_lot = wafer_mean.groupby(level="lot").transform("mean")
    ms_wafer = n * ((wafer_mean - by_lot) ** 2).sum() / (a * (b - 1))
    by_wafer = metrology.groupby(["lot", "wafer_id"])["value"].transform("mean")
    ms_site = ((metrology["value"] - by_wafer) ** 2).sum() / (a * b * (n - 1))
    out = pd.DataFrame(
        {
            "source": ["Lot to lot", "Wafer to wafer", "Within wafer"],
            "variance": [
                max(0.0, (ms_lot - ms_wafer) / (b * n)),
                max(0.0, (ms_wafer - ms_site) / n),
                ms_site,
            ],
        }
    )
    out["sigma"] = np.sqrt(out["variance"])
    out["share_pct"] = 100 * out["variance"] / out["variance"].sum()
    return out


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Adjusted p-values that control the false discovery rate over many comparisons."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1)
    return adjusted


def lot_table(wafers: pd.DataFrame, steps: tuple[str, ...]) -> pd.DataFrame:
    """One row per lot. Tools process whole lots, so the lot is the independent unit."""
    varying = wafers.groupby("lot")[list(steps)].nunique().max()
    if (varying > 1).any():
        raise ValueError(f"lots split over tools at: {list(varying[varying > 1].index)}")
    table = wafers.groupby("lot").agg(
        lot_index=("lot_index", "first"),
        **{s: (s, "first") for s in steps},
        failed=("failed", "sum"),
        dies=("dies", "sum"),
    )
    table["loss_pct"] = 100 * table["failed"] / table["dies"]
    return table


def class_rate(wafers: pd.DataFrame, pattern: str, class_column: str = "label") -> pd.Series:
    """Percentage of wafers in each lot that carry ``pattern``."""
    return 100 * (wafers[class_column] == pattern).groupby(wafers["lot"]).mean()


def _design(frame: pd.DataFrame, steps: list[str]) -> np.ndarray:
    parts = [np.ones((len(frame), 1))]
    for s in steps:
        parts.append(pd.get_dummies(frame[s], drop_first=True).to_numpy(float))
    return np.hstack(parts)


def _rss(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(((y - x @ beta) ** 2).sum()), int(np.linalg.matrix_rank(x))


def tool_commonality(
    lots: pd.DataFrame, response: str, steps: tuple[str, ...], n_perm: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Rank process steps by how strongly tool choice goes with ``response``.

    Two views are given for each step.

    * One factor at a time: Kruskal-Wallis test. It is easily fooled when tool choices at
      two steps are correlated.
    * Adjusted: F statistic for the step after accounting for all other steps, with a p-value
      from permuting the residuals of the reduced model (Freedman-Lane), so normality is not
      assumed.

    Adjustment only covers the steps in the table. Something unrecorded can still confound.
    """
    y = lots[response].to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = []
    for step in steps:
        groups = [g.to_numpy(float) for _, g in lots.groupby(step)[response]]
        means = lots.groupby(step)[response].mean()
        constant = np.ptp(y) == 0
        raw_p = 1.0 if constant or len(groups) < 2 else float(stats.kruskal(*groups).pvalue)

        reduced = _design(lots, [s for s in steps if s != step])
        full = _design(lots, list(steps))
        rss_reduced, rank_reduced = _rss(reduced, y)
        rss_full, rank_full = _rss(full, y)
        df1, df2 = rank_full - rank_reduced, len(y) - rank_full
        adjusted_p, partial_r2 = 1.0, 0.0
        if df1 > 0 and df2 > 0 and rss_reduced > 1e-12:
            partial_r2 = 1 - rss_full / rss_reduced
            fitted = reduced @ np.linalg.lstsq(reduced, y, rcond=None)[0]
            permuted = rng.permuted(np.tile(y - fitted, (n_perm, 1)), axis=1) + fitted
            q_red, q_full = (np.linalg.svd(m, full_matrices=False) for m in (reduced, full))
            u_red = q_red[0][:, q_red[1] > 1e-9]
            u_full = q_full[0][:, q_full[1] > 1e-9]
            total = (permuted**2).sum(axis=1)
            rr = total - ((permuted @ u_red) ** 2).sum(axis=1)
            rf = total - ((permuted @ u_full) ** 2).sum(axis=1)
            exceed = (1 - rf / rr >= partial_r2 - 1e-12).sum()
            adjusted_p = (1 + exceed) / (1 + n_perm)
        rows.append(
            {
                "step": step,
                "worst_tool": means.idxmax(),
                "worst_mean": means.max(),
                "best_mean": means.min(),
                "gap": means.max() - means.min(),
                "p_one_factor": raw_p,
                "p_adjusted_model": float(adjusted_p),
                "partial_r2": float(max(0.0, partial_r2)),
            }
        )
    out = pd.DataFrame(rows)
    out["q_one_factor"] = benjamini_hochberg(out["p_one_factor"].to_numpy())
    out["q_adjusted_model"] = benjamini_hochberg(out["p_adjusted_model"].to_numpy())
    return out.sort_values("partial_r2", ascending=False, ignore_index=True)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Association between two tool choices (0 = independent, 1 = fully tied)."""
    table = pd.crosstab(a, b).to_numpy()
    k = min(table.shape) - 1
    if k < 1:
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.sum() * k)))


def confounding_matrix(lots: pd.DataFrame, steps: tuple[str, ...]) -> pd.DataFrame:
    """Cramer's V for each pair of steps. High values warn that their effects may be mixed."""
    return pd.DataFrame(
        [[1.0 if a == b else cramers_v(lots[a], lots[b]) for b in steps] for a in steps],
        index=list(steps),
        columns=list(steps),
    )


def parameter_correlation(wafers: pd.DataFrame, metrology: pd.DataFrame, response: pd.Series):
    """Spearman correlation between lot-mean measurements and a lot-level response."""
    means = metrology.groupby(["parameter", "lot"])["value"].mean().unstack("parameter")
    rows = []
    for parameter in means.columns:
        joined = pd.concat([means[parameter], response.rename("response")], axis=1).dropna()
        if joined["response"].nunique() < 2:
            rho, p = 0.0, 1.0
        else:
            rho, p = stats.spearmanr(joined[parameter], joined["response"])
        rows.append({"parameter": parameter, "rho": float(rho), "p_value": float(p)})
    out = pd.DataFrame(rows)
    out["q_value"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out.sort_values("rho", key=np.abs, ascending=False, ignore_index=True)

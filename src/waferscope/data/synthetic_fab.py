"""Synthetic fab history: lots, tools, inline metrology and the wafer maps they lead to.

WM-811K holds no process data at all: no tool IDs, timestamps or measurements. To exercise the
SPC and variation methods we simulate a small line and PLANT known problems in it. Because the
causes are known, we can check whether the analysis finds them, and whether it is fooled by a
deliberately planted confounder.

All parameter values are illustrative round numbers. None come from a real process.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from waferscope.data.synthetic_wafers import generate_wafer
from waferscope.wafer import NONE_CLASS, die_counts

TOOLS = {
    "litho": ("LITHO-1", "LITHO-2", "LITHO-3"),
    "etch": ("ETCH-1", "ETCH-2", "ETCH-3"),
    "deposition": ("CVD-1", "CVD-2"),
    "cmp": ("CMP-1", "CMP-2"),
}


@dataclass(frozen=True)
class Parameter:
    step: str
    label: str
    unit: str
    target: float
    lsl: float
    usl: float
    lot_sd: float
    wafer_sd: float
    site_sd: float


PARAMETERS = {
    "cd_nm": Parameter(
        "litho", "Critical dimension after litho", "nm", 45.0, 42.0, 48.0, 0.35, 0.30, 0.45
    ),
    "etch_depth_nm": Parameter("etch", "Etch depth", "nm", 300.0, 285.0, 315.0, 1.4, 1.2, 2.0),
    "film_thickness_nm": Parameter(
        "deposition", "Deposited film thickness", "nm", 100.0, 94.0, 106.0, 0.6, 0.5, 0.9
    ),
    "cmp_removal_nm": Parameter("cmp", "CMP removal", "nm", 50.0, 44.0, 56.0, 0.6, 0.6, 0.9),
}
N_SITES = 9
GRID = (39, 39)

# Planted problems. Lot numbers count from 0.
ETCH_DRIFT_START = 48
CVD_SHIFT_WINDOW = (30, 42)

PLANTED_CAUSES = (
    {
        "cause": "ETCH-3 etch depth drifts upward",
        "tool": "ETCH-3",
        "parameter": "etch_depth_nm",
        "lots": f"{ETCH_DRIFT_START} onward",
        "effect": "Edge-Ring wafers become more likely",
    },
    {
        "cause": "CVD-2 film thickness steps up after a simulated maintenance event",
        "tool": "CVD-2",
        "parameter": "film_thickness_nm",
        "lots": f"{CVD_SHIFT_WINDOW[0]} to {CVD_SHIFT_WINDOW[1] - 1}",
        "effect": "Center wafers become more likely",
    },
    {
        "cause": "CMP-1 is more likely to scratch wafers",
        "tool": "CMP-1",
        "parameter": None,
        "lots": "all",
        "effect": "Scratch wafers are more likely, with no shift in measured removal",
    },
)
PLANTED_CONFOUNDER = (
    "LITHO-2 has no effect on yield, but 80 % of ETCH-3 lots are routed through it. "
    "It therefore looks guilty in a one-factor comparison."
)


@dataclass
class SyntheticFab:
    """``wafers`` has one row per wafer, ``metrology`` one row per wafer, parameter and site."""

    wafers: pd.DataFrame
    metrology: pd.DataFrame
    maps: list[np.ndarray]


def generate_fab(n_lots: int = 80, wafers_per_lot: int = 10, seed: int = 42) -> SyntheticFab:
    """Simulate ``n_lots`` lots in time order. Fully determined by ``seed``."""
    if n_lots < 2 or wafers_per_lot < 2:
        raise ValueError("need at least 2 lots and 2 wafers per lot")
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-06 08:00")
    wafer_rows, metrology_parts, maps = [], [], []

    for lot in range(n_lots):
        etch = rng.choice(TOOLS["etch"])
        litho_p = (0.10, 0.80, 0.10) if etch == "ETCH-3" else (0.45, 0.10, 0.45)
        tools = {
            "litho": rng.choice(TOOLS["litho"], p=litho_p),
            "etch": etch,
            "deposition": rng.choice(TOOLS["deposition"]),
            "cmp": rng.choice(TOOLS["cmp"]),
        }
        etch_drift = 0.0
        if etch == "ETCH-3" and lot >= ETCH_DRIFT_START:
            etch_drift = min(2.0 + 0.35 * (lot - ETCH_DRIFT_START), 9.0)
        cvd_active = tools["deposition"] == "CVD-2" and lot in range(*CVD_SHIFT_WINDOW)
        shift = {"etch_depth_nm": etch_drift, "film_thickness_nm": 3.0 if cvd_active else 0.0}

        p_class = {
            "Edge-Ring": 0.02 + 0.07 * etch_drift,
            "Center": 0.02 + (0.55 if cvd_active else 0.0),
            "Scratch": 0.02 + (0.14 if tools["cmp"] == "CMP-1" else 0.0),
            "Loc": 0.03,
            "Edge-Loc": 0.03,
            "Donut": 0.01,
            "Random": 0.01,
        }
        scale = min(1.0, 0.95 / sum(p_class.values()))
        names = [*p_class, NONE_CLASS]
        probs = np.array([p * scale for p in p_class.values()])
        probs = np.append(probs, 1 - probs.sum())
        lot_background = float(np.clip(rng.normal(0.05, 0.012), 0.015, 0.12))
        lot_offset = {k: rng.normal(0, p.lot_sd) for k, p in PARAMETERS.items()}

        for w in range(wafers_per_lot):
            pattern = str(rng.choice(names, p=probs))
            wafer_map = generate_wafer(
                pattern, rng, GRID, severity=rng.uniform(0.7, 1.05), background=lot_background
            )
            total, failed = die_counts(wafer_map)
            wafer_id = f"L{lot:03d}-W{w + 1:02d}"
            maps.append(wafer_map)
            wafer_rows.append(
                {
                    "wafer_id": wafer_id,
                    "lot": f"L{lot:03d}",
                    "lot_index": lot,
                    "wafer": w + 1,
                    "time": start + pd.Timedelta(hours=18 * lot, minutes=6 * w),
                    **tools,
                    "label": pattern,
                    "dies": total,
                    "failed": failed,
                    "yield": 1 - failed / total,
                }
            )
            for key, par in PARAMETERS.items():
                mean = par.target + shift.get(key, 0.0) + lot_offset[key]
                mean += rng.normal(0, par.wafer_sd)
                metrology_parts.append(
                    pd.DataFrame(
                        {
                            "wafer_id": wafer_id,
                            "lot": f"L{lot:03d}",
                            "lot_index": lot,
                            "parameter": key,
                            "tool": tools[par.step],
                            "site": np.arange(1, N_SITES + 1),
                            "value": mean + rng.normal(0, par.site_sd, N_SITES),
                        }
                    )
                )
    return SyntheticFab(
        pd.DataFrame(wafer_rows), pd.concat(metrology_parts, ignore_index=True), maps
    )

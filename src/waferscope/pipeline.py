"""End-to-end experiments and the workspaces that the app displays."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from waferscope import __version__
from waferscope.data.synthetic_fab import generate_fab
from waferscope.data.synthetic_wafers import generate_corpus
from waferscope.data.wm811k import clean_frame, read_legacy_frame, summarise
from waferscope.ml.features import FEATURE_NAMES, feature_matrix
from waferscope.ml.train import candidate_models, coverage_curve, evaluate, lot_split, select_model
from waferscope.provenance import Provenance

DATA_DIR = Path("data/processed/wm811k")
REPORTS_DIR = Path("reports")
SEED = 0


@dataclass
class Workspace:
    """Everything the app needs for one dataset. ``metrology`` is None without process data."""

    name: str
    provenance: Provenance
    wafers: pd.DataFrame
    maps: list[np.ndarray]
    features: np.ndarray
    proba: np.ndarray
    classes: np.ndarray
    metrology: pd.DataFrame | None = None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _score(model, x, y, lots, split) -> dict:
    proba = model.predict_proba(x[split.test])
    pred = model.classes_[proba.argmax(axis=1)]
    result = evaluate(y[split.test], pred, lots[split.test])
    result["coverage_curve"] = coverage_curve(y[split.test], proba, model.classes_)
    return result


# --- Synthetic data ---------------------------------------------------------------------------


def run_synthetic_experiment(reports: Path = REPORTS_DIR) -> dict:
    """Model comparison on synthetic wafers. It checks the pipeline, not real performance."""
    maps, y, lots = generate_corpus()
    x = feature_matrix(maps)
    split = lot_split(lots, seed=SEED)
    best, cv = select_model(x[split.train], y[split.train], lots[split.train], SEED)
    model = candidate_models(SEED)[best].fit(x[split.train], y[split.train])
    report = {
        "dataset": "synthetic wafer corpus",
        "provenance": Provenance.SYNTHETIC.label,
        "warning": "Synthetic wafers only. These scores do not predict accuracy on real wafers.",
        "seed": SEED,
        "versions": {"waferscope": __version__, "scikit-learn": sklearn.__version__},
        "train_wafers": int(len(split.train)),
        "cv_macro_f1": cv,
        "selected_model": best,
        "test": _score(model, x, y, lots, split),
    }
    _write_json(reports / "synthetic_metrics.json", report)
    return report


@lru_cache(maxsize=1)
def synthetic_workspace() -> Workspace:
    """Simulated fab scored by a model trained on a separate synthetic corpus."""
    maps, y, _ = generate_corpus()
    model = candidate_models(SEED)["random_forest"].fit(feature_matrix(maps), y)
    fab = generate_fab()
    x = feature_matrix(fab.maps)
    proba = model.predict_proba(x)
    wafers = fab.wafers.assign(
        predicted=model.classes_[proba.argmax(axis=1)], confidence=proba.max(axis=1)
    )
    return Workspace(
        "Synthetic fab",
        Provenance.SYNTHETIC,
        wafers,
        fab.maps,
        x,
        proba,
        model.classes_,
        fab.metrology,
    )


# --- WM-811K ----------------------------------------------------------------------------------


def _pack(maps: list[np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "cells": np.concatenate([m.ravel() for m in maps]),
        "shapes": np.array([m.shape for m in maps], dtype=np.int32),
    }


def _unpack(store) -> list[np.ndarray]:
    shapes, cells = store["shapes"], store["cells"]
    ends = np.cumsum(shapes[:, 0].astype(np.int64) * shapes[:, 1])
    starts = np.concatenate([[0], ends[:-1]])
    return [cells[a:b].reshape(s) for a, b, s in zip(starts, ends, shapes, strict=True)]


def prepare_wm811k(source: Path, out: Path = DATA_DIR, reports: Path = REPORTS_DIR) -> dict:
    """Validate LSWMD.pkl, keep the labelled wafers and cache their features."""
    meta, maps = clean_frame(read_legacy_frame(source))
    summary = summarise(meta)
    keep = np.flatnonzero(meta["label"].notna())
    meta, maps = meta.iloc[keep].reset_index(drop=True), [maps[i] for i in keep]
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out / "meta.parquet")
    np.savez_compressed(out / "maps.npz", **_pack(maps))
    np.save(out / "features.npy", feature_matrix(maps, n_jobs=-1))
    _write_json(reports / "wm811k_summary.json", summary)
    return summary


def _load_prepared(folder: Path) -> tuple[pd.DataFrame, np.ndarray]:
    if not (folder / "features.npy").exists():
        raise FileNotFoundError(f"no prepared WM-811K data in {folder}; run prepare-wm811k first")
    return pd.read_parquet(folder / "meta.parquet"), np.load(folder / "features.npy")


def _cap_none(y: np.ndarray, index: np.ndarray, rng: np.random.Generator, cap: int) -> np.ndarray:
    """Thin the huge pattern-free class in TRAINING data only; test data keeps its true mix."""
    none = index[y[index] == "none"]
    if len(none) <= cap:
        return index
    return np.sort(np.concatenate([index[y[index] != "none"], rng.choice(none, cap, False)]))


def run_wm811k_experiment(
    folder: Path = DATA_DIR, reports: Path = REPORTS_DIR, none_cap: int = 20_000
) -> dict:
    """Train on WM-811K and evaluate three ways.

    1. Lot-grouped hold-out: the headline result.
    2. Random wafer split with the same model: shows whether lot leakage inflates the score.
    3. The Training/Test labels published with the dataset.
    """
    meta, x = _load_prepared(folder)
    y, lots = meta["label"].to_numpy(str), meta["lot"].to_numpy(str)
    rng = np.random.default_rng(SEED)

    split = lot_split(lots, seed=SEED)
    train = _cap_none(y, split.train, rng, none_cap)
    best, cv = select_model(x[train], y[train], lots[train], SEED, folds=3)
    model = candidate_models(SEED)[best].fit(x[train], y[train])
    headline = _score(model, x, y, lots, split)

    def rerun(train_index: np.ndarray, test_index: np.ndarray) -> dict:
        capped = _cap_none(y, train_index, rng, none_cap)
        fitted = candidate_models(SEED)[best].fit(x[capped], y[capped])
        result = evaluate(y[test_index], fitted.predict(x[test_index]), lots[test_index])
        shared = np.isin(lots[test_index], np.unique(lots[train_index])).mean()
        result["test_wafers_from_training_lots"] = float(shared)
        return result

    order = rng.permutation(len(y))
    random_split = rerun(np.sort(order[len(split.test) :]), np.sort(order[: len(split.test)]))
    published = meta["published_split"].to_numpy(str)
    published_split = rerun(
        np.flatnonzero(published == "Training"), np.flatnonzero(published == "Test")
    )
    report = {
        "dataset": "WM-811K labelled wafers",
        "provenance": Provenance.REAL.label,
        "seed": SEED,
        "versions": {"waferscope": __version__, "scikit-learn": sklearn.__version__},
        "train_wafers": int(len(train)),
        "none_cap_in_training": none_cap,
        "cv_macro_f1": cv,
        "selected_model": best,
        "test": headline,
        "random_wafer_split": random_split,
        "published_split": published_split,
    }
    _write_json(reports / "wm811k_metrics.json", report)
    joblib.dump(
        {"model": model, "test": split.test, "features": FEATURE_NAMES}, folder / "model.joblib"
    )
    return report


@lru_cache(maxsize=1)
def wm811k_workspace(folder: Path = DATA_DIR, max_wafers: int = 6000) -> Workspace | None:
    """Held-out WM-811K wafers with predictions, or None if the data was not prepared here."""
    if not (folder / "model.joblib").exists():
        return None
    saved = joblib.load(folder / "model.joblib")  # written locally by run_wm811k_experiment
    meta, x = _load_prepared(folder)
    test = saved["test"]
    # Take whole held-out lots in random order until the display limit is reached.
    lots = meta["lot"].iloc[test]
    order = np.random.default_rng(SEED).permutation(lots.unique())
    running = lots.value_counts().reindex(order).cumsum()
    chosen = test[lots.isin(running[running <= max_wafers].index).to_numpy()]
    with np.load(folder / "maps.npz") as store:
        maps = _unpack(store)
    model = saved["model"]
    proba = model.predict_proba(x[chosen])
    wafers = meta.iloc[chosen].reset_index(drop=True)
    wafers = wafers.assign(
        predicted=model.classes_[proba.argmax(axis=1)], confidence=proba.max(axis=1)
    )
    return Workspace(
        "WM-811K (held-out lots)",
        Provenance.REAL,
        wafers,
        [maps[i] for i in chosen],
        x[chosen],
        proba,
        model.classes_,
    )


def load_report(name: str, reports: Path = REPORTS_DIR) -> dict | None:
    path = reports / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None

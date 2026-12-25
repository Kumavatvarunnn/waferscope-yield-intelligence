"""Model definitions, lot-aware splitting, evaluation and similarity search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from waferscope.wafer import ALL_CLASSES


def candidate_models(seed: int = 0, n_jobs: int = -1) -> dict:
    """Baselines first. A complex model is only worth keeping if it beats the simple ones."""
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=n_jobs,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed,
        ),
    }


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    test: np.ndarray


def lot_split(lots: np.ndarray, test_size: float = 0.25, seed: int = 0) -> Split:
    """Hold out whole lots.

    Wafers of one lot share equipment and often share a defect. If a lot straddles the split
    the test set contains near-copies of training wafers and the score is optimistic.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(splitter.split(np.zeros(len(lots)), groups=lots))
    return Split(train, test)


def select_model(
    x: np.ndarray, y: np.ndarray, lots: np.ndarray, seed: int = 0, folds: int = 4
) -> tuple[str, dict[str, float]]:
    """Choose a model by lot-grouped cross-validated macro-F1 on the TRAINING data only."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = {}
    for name, model in candidate_models(seed).items():
        pred = cross_val_predict(model, x, y, groups=lots, cv=cv)
        scores[name] = float(f1_score(y, pred, average="macro", zero_division=0))
    return max(scores, key=scores.get), scores


def _macro_f1(matrix: np.ndarray) -> float:
    tp = np.diag(matrix).astype(float)
    denominator = matrix.sum(0) + matrix.sum(1)
    present = denominator > 0
    return float(np.mean(2 * tp[present] / denominator[present]))


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lots: np.ndarray,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Class-wise metrics with a 95 % interval from resampling whole lots.

    Resampling lots rather than wafers keeps correlated wafers together. Treating them as
    independent would make the interval too narrow.
    """
    classes = [c for c in ALL_CLASSES if c in set(y_true) | set(y_pred)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    index = {c: i for i, c in enumerate(classes)}
    _, lot_code = np.unique(lots, return_inverse=True)
    per_lot = np.zeros((lot_code.max() + 1, len(classes), len(classes)))
    np.add.at(per_lot, (lot_code, [index[c] for c in y_true], [index[c] for c in y_pred]), 1)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        weights = np.bincount(rng.integers(0, len(per_lot), len(per_lot)), minlength=len(per_lot))
        boot.append(_macro_f1(np.tensordot(weights, per_lot, axes=1)))
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    return {
        "n_wafers": int(len(y_true)),
        "n_lots": int(len(per_lot)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "balanced_accuracy": float(np.mean(recall[support > 0])),
        "macro_f1": _macro_f1(matrix),
        "macro_f1_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
        "per_class": {
            c: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
    }


def coverage_curve(
    y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, thresholds=None
) -> list[dict]:
    """Accuracy of automatic calls if wafers below a confidence threshold go to a person."""
    thresholds = np.arange(0, 1.0, 0.05) if thresholds is None else thresholds
    confidence = proba.max(axis=1)
    correct = classes[proba.argmax(axis=1)] == y_true
    rows = []
    for t in thresholds:
        kept = confidence >= t
        rows.append(
            {
                "threshold": round(float(t), 2),
                "coverage": float(kept.mean()),
                "accuracy": float(correct[kept].mean()) if kept.any() else None,
            }
        )
    return rows


def nearest_wafers(x: np.ndarray, query: int, k: int = 5) -> np.ndarray:
    """Indices of the ``k`` wafers with the most similar standardised features."""
    spread = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(spread > 0, spread, 1)
    distance = np.linalg.norm(z - z[query], axis=1)
    distance[query] = np.inf
    return np.argsort(distance)[:k]

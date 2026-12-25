"""Loader for the public WM-811K wafer map dataset (``LSWMD.pkl``).

The file is a Python 2 era pandas pickle. Two problems follow:

* unpickling can run arbitrary code, so a plain ``pickle.load`` on a download is unsafe;
* the internal pandas classes it names no longer exist in current pandas.

``_LegacyUnpickler`` solves both. It only resolves a short allow-list of names and replaces
the pandas classes with inert stand-ins, from which we read the column arrays directly.
"""

from __future__ import annotations

import codecs
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from waferscope.wafer import ALL_CLASSES, die_counts, validate_map

EXPECTED_COLUMNS = {"waferMap", "dieSize", "lotName", "waferIndex", "failureType"}
# The published file misspells this column, so both spellings are accepted.
SPLIT_COLUMNS = ("trianTestLabel", "trainTestLabel")


class _Stub:
    """Inert replacement for a pandas class. It only stores what the pickle gives it."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.state = None

    def __setstate__(self, state):
        self.state = state


class _Frame(_Stub):
    pass


class _Manager(_Stub):
    pass


class _Index(_Stub):
    pass


def _new_index(cls, kwargs):
    index = _Index()
    index.state = kwargs
    return index


def _reconstructor(cls, base, state):
    if cls not in (_Frame, _Manager, _Index):
        raise pickle.UnpicklingError(f"refusing to rebuild {cls!r}")
    return cls()


def _numpy_reconstruct():
    # The defining module was renamed in NumPy 2.
    return np.empty(0).__reduce__()[0]


def _numpy_scalar():
    return np.float64(0).__reduce__()[0]


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.split(".")[0] == "pandas":
            if name == "DataFrame":
                return _Frame
            if name == "BlockManager":
                return _Manager
            if name == "_new_Index":
                return _new_index
            if name.endswith("Index"):
                return _Index
        if module in ("copy_reg", "copyreg") and name == "_reconstructor":
            return _reconstructor
        if module in ("__builtin__", "builtins") and name in ("object", "slice"):
            return {"object": object, "slice": slice}[name]
        if module == "_codecs" and name == "encode":
            return codecs.encode
        if module.split(".")[0] == "numpy":
            if name in ("ndarray", "dtype"):
                return getattr(np, name)
            if name == "_reconstruct":
                return _numpy_reconstruct()
            if name == "scalar":
                return _numpy_scalar()
        raise pickle.UnpicklingError(f"blocked name in pickle: {module}.{name}")


def _index_values(index: _Index) -> np.ndarray:
    state = index.state
    if isinstance(state, dict):
        if "data" in state:
            return np.asarray(state["data"])
        return np.arange(state["start"], state["stop"], state["step"])
    if isinstance(state, tuple):
        return np.asarray(state[0])
    raise ValueError("unsupported index layout in pickle")


def read_legacy_frame(path: str | Path) -> pd.DataFrame:
    """Read a legacy pandas DataFrame pickle without executing code from it."""
    with open(path, "rb") as handle:
        frame = _LegacyUnpickler(handle, encoding="latin1").load()
    if not isinstance(frame, _Frame) or not isinstance(frame.state, dict):
        raise ValueError("file does not contain a legacy pandas DataFrame")
    manager = frame.state.get("_data", frame.state.get("_mgr"))
    layout = manager.state[3]["0.14.1"]
    names = [str(n) for n in _index_values(layout["axes"][0])]
    columns: dict[str, np.ndarray] = {}
    for block in layout["blocks"]:
        locs = block["mgr_locs"]
        positions = range(len(names))[locs] if isinstance(locs, slice) else locs
        for row, position in zip(block["values"], positions, strict=True):
            columns[names[int(position)]] = row
    return pd.DataFrame({name: columns[name] for name in names})


def _unwrap(cell) -> str | None:
    """Labels are stored as nested arrays such as ``[['Edge-Ring']]``; empty means unlabelled."""
    flat = np.asarray(cell, dtype=object).ravel()
    return str(flat[0]) if flat.size else None


def clean_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Validate the raw table and return tidy metadata plus the wafer maps."""
    missing = EXPECTED_COLUMNS - set(raw.columns)
    split_col = next((c for c in SPLIT_COLUMNS if c in raw.columns), None)
    if missing or split_col is None:
        raise ValueError(f"not a WM-811K table; missing columns {sorted(missing) or 'split label'}")
    label = raw["failureType"].map(_unwrap)
    unknown = set(label.dropna()) - set(ALL_CLASSES)
    if unknown:
        raise ValueError(f"unexpected failure types: {sorted(unknown)}")

    maps = [validate_map(m) for m in raw["waferMap"]]
    counts = np.array([die_counts(m) for m in maps])
    meta = pd.DataFrame(
        {
            "lot": raw["lotName"].astype(str).to_numpy(),
            "wafer": raw["waferIndex"].astype(int).to_numpy(),
            "label": label.to_numpy(),
            "published_split": raw[split_col].map(_unwrap).to_numpy(),
            "rows": [m.shape[0] for m in maps],
            "cols": [m.shape[1] for m in maps],
            "dies": counts[:, 0],
            "failed": counts[:, 1],
        }
    )
    meta["yield"] = 1 - meta["failed"] / meta["dies"]
    meta.insert(0, "wafer_id", meta["lot"] + "-W" + meta["wafer"].astype(str).str.zfill(2))
    return meta, maps


def summarise(meta: pd.DataFrame) -> dict:
    """Counts that describe the file, used to check it against the published figures."""
    labelled = meta["label"].notna()
    return {
        "wafers": int(len(meta)),
        "lots": int(meta["lot"].nunique()),
        "labelled": int(labelled.sum()),
        "with_pattern": int((labelled & (meta["label"] != "none")).sum()),
        "distinct_grid_shapes": int(meta.groupby(["rows", "cols"]).ngroups),
        "class_counts": {k: int(v) for k, v in meta["label"].value_counts().items()},
        "published_split_counts": {
            k: int(v) for k, v in meta["published_split"].value_counts().items()
        },
    }

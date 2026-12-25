"""The fixture imitates the published pickle layout. It contains no WM-811K data."""

import pickle
import sys
import types

import numpy as np
import pytest

from waferscope.data.wm811k import clean_frame, read_legacy_frame, summarise


def _legacy_pickle(path, split_name="trianTestLabel"):
    """Write a pickle that names old pandas classes, using temporary look-alike modules."""
    names = ["pandas.core.frame", "pandas.core.internals", "pandas.indexes.base"]
    fakes = {n: types.ModuleType(n) for n in names}

    class Base:
        def __init__(self, state=None):
            self.saved = state

        def __reduce_ex__(self, protocol):
            import copyreg

            return copyreg._reconstructor, (type(self), object, None), self.saved

    def make(module, name):
        cls = type(name, (Base,), {"__module__": module})
        setattr(fakes[module], name, cls)
        return cls

    frame_cls = make(names[0], "DataFrame")
    manager_cls = make(names[1], "BlockManager")
    index_cls = make(names[2], "Index")

    def _new_Index(cls, d):  # noqa: N802
        raise NotImplementedError

    _new_Index.__module__, _new_Index.__qualname__ = names[2], "_new_Index"
    fakes[names[2]]._new_Index = _new_Index

    class IndexValue:
        def __init__(self, values):
            self.values = np.array(values, dtype=object)

        def __reduce__(self):
            return _new_Index, (index_cls, {"data": self.values, "name": None})

    maps = [
        np.array([[0, 1, 0], [1, 2, 1]], np.uint8),
        np.ones((2, 2), np.uint8),
        np.array([[2, 2], [2, 1]], np.uint8),
    ]
    objects = np.empty((4, 3), dtype=object)
    for i, m in enumerate(maps):
        objects[0, i] = m
        objects[1, i] = "lot1" if i < 2 else "lot2"
    for i, (split, label) in enumerate([("Training", "Center"), (None, None), ("Test", "none")]):
        objects[2, i] = np.array([[split]] if split else [], dtype=object)
        objects[3, i] = np.array([[label]] if label else [], dtype=object)
    columns = ["dieSize", "failureType", "lotName", split_name, "waferIndex", "waferMap"]
    blocks = [
        {"values": np.array([[4.0, 4.0, 4.0], [1.0, 2.0, 1.0]]), "mgr_locs": slice(0, 8, 4)},
        {"values": objects, "mgr_locs": np.array([5, 2, 3, 1])},
    ]
    axes = [IndexValue(columns), IndexValue([0, 1, 2])]
    manager = manager_cls((axes, [], [], {"0.14.1": {"axes": axes, "blocks": blocks}}))
    frame = frame_cls({"_data": manager, "_typ": "dataframe", "_metadata": []})
    real = {n: sys.modules.get(n) for n in names}
    sys.modules.update(fakes)
    try:
        path.write_bytes(pickle.dumps(frame, protocol=2))
    finally:
        for name, module in real.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module


def test_legacy_pickle_round_trip(tmp_path):
    path = tmp_path / "LSWMD.pkl"
    _legacy_pickle(path)
    meta, maps = clean_frame(read_legacy_frame(path))
    assert meta["wafer_id"].tolist() == ["lot1-W01", "lot1-W02", "lot2-W01"]
    assert meta["label"].iloc[0] == "Center" and meta["label"].isna().iloc[1]
    assert meta["published_split"].iloc[2] == "Test"
    assert meta["yield"].tolist() == pytest.approx([0.75, 1.0, 0.25])
    assert maps[0].shape == (2, 3)
    summary = summarise(meta)
    assert (summary["wafers"], summary["lots"], summary["labelled"]) == (3, 2, 2)
    assert summary["with_pattern"] == 1


class _Attack:
    def __reduce__(self):
        import os

        return os.system, ("echo unsafe",)


@pytest.mark.parametrize("payload", [_Attack(), {"a": print}])
def test_code_in_a_pickle_is_blocked(tmp_path, payload):
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps(payload))
    with pytest.raises(pickle.UnpicklingError, match="blocked name"):
        read_legacy_frame(path)


def test_wrong_table_is_rejected(tmp_path):
    path = tmp_path / "x.pkl"
    _legacy_pickle(path, split_name="somethingElse")
    with pytest.raises(ValueError, match="missing columns"):
        clean_frame(read_legacy_frame(path))

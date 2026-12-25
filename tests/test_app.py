import json

import numpy as np
import pandas as pd
import pytest
from plotly.utils import PlotlyJSONEncoder

from waferscope import pipeline
from waferscope.app import pages
from waferscope.app.main import create_app, filter_wafers
from waferscope.data.synthetic_wafers import generate_corpus
from waferscope.provenance import Provenance


def _json(component) -> str:
    return json.dumps(component, cls=PlotlyJSONEncoder)


@pytest.mark.parametrize("path", pages.PAGES)
def test_every_page_renders(workspace, path):
    text = _json(pages.PAGES[path][2](workspace))
    assert len(text) > 200


@pytest.mark.parametrize("kind", ["individuals", "ewma", "xbar"])
@pytest.mark.parametrize("tool", ["All", "ETCH-3"])
def test_spc_body(workspace, kind, tool):
    text = _json(pages.spc_body(workspace, "etch_depth_nm", kind, tool, 24))
    assert "Synthetic data" in text


@pytest.mark.parametrize("response", ["loss_pct", "Edge-Ring", "Donut"])
def test_variation_body_never_claims_a_cause(workspace, response):
    text = _json(pages.variation_body(workspace, response, "etch")).lower()
    assert "hypothesis" in text and "root cause" not in text


@pytest.mark.parametrize("column", ["label", "predicted"])
@pytest.mark.parametrize("subset", ["all", "none"])
def test_yield_body(workspace, column, subset):
    assert ("Model prediction" in _json(pages.yield_body(workspace, column, subset))) == (
        column == "predicted"
    )


def test_filters(workspace):
    wrong = filter_wafers(workspace, "All", "All", "wrong", "All")
    w = workspace.wafers.loc[wrong]
    assert len(w) and (w["label"] != w["predicted"]).all()
    assert set(
        workspace.wafers.loc[filter_wafers(workspace, "Loc", "All", "all", "All"), "label"]
    ) == {"Loc"}


def test_app_serves_layout_and_callback(workspace):
    client = create_app({"synthetic": workspace}).server.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/_dash-layout").status_code == 200
    names = ["nav.children", "heading.children", "page.children"]
    body = {
        "output": ".." + "...".join(names) + "..",
        "outputs": [dict(zip(("id", "property"), n.split("."), strict=True)) for n in names],
        "inputs": [
            {"id": "url", "property": "pathname", "value": "/spc"},
            {"id": "source", "property": "value", "value": "synthetic"},
        ],
        "changedPropIds": ["url.pathname"],
    }
    response = client.post("/_dash-update-component", json=body)
    assert response.status_code == 200 and "Process control" in response.get_data(as_text=True)


def test_wm811k_pipeline_on_stand_in_data(tmp_path, monkeypatch):
    """Runs the WM-811K code path on synthetic wafers in a temporary folder."""
    maps, y, lots = generate_corpus(6, 4, seed=1)
    meta = pd.DataFrame(
        {
            "lot": lots,
            "wafer": np.arange(len(y)) % 4 + 1,
            "label": y,
            "published_split": np.where(np.arange(len(y)) % 3 == 0, "Test", "Training"),
            "dies": [int((m > 0).sum()) for m in maps],
            "failed": [int((m == 2).sum()) for m in maps],
        }
    )
    meta["yield"] = 1 - meta["failed"] / meta["dies"]
    meta.insert(0, "wafer_id", meta["lot"] + "-" + meta["wafer"].astype(str))
    meta["rows"], meta["cols"] = [m.shape[0] for m in maps], [m.shape[1] for m in maps]
    monkeypatch.setattr(pipeline, "read_legacy_frame", lambda path: None)
    monkeypatch.setattr(pipeline, "clean_frame", lambda raw: (meta, maps))
    data, reports = tmp_path / "data", tmp_path / "reports"
    pipeline.prepare_wm811k("unused", data, reports)
    report = pipeline.run_wm811k_experiment(data, reports, none_cap=12)
    assert report["random_wafer_split"]["test_wafers_from_training_lots"] > 0.5
    assert pipeline.load_report("wm811k_metrics", reports)["test"]["macro_f1"] > 0.3

    pipeline.wm811k_workspace.cache_clear()
    ws = pipeline.wm811k_workspace(data)
    pipeline.wm811k_workspace.cache_clear()
    assert ws.provenance is Provenance.REAL and ws.metrology is None
    assert [int((m == 2).sum()) for m in ws.maps] == ws.wafers["failed"].tolist()
    for path in ("/", "/yield", "/spc", "/variation"):
        assert _json(pages.PAGES[path][2](ws))
    assert "Not available for this dataset" in _json(pages.spc_page(ws))

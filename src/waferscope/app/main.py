"""Dash application: shell, routing and callbacks."""

from __future__ import annotations

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from waferscope.app import figures as fg
from waferscope.app import pages
from waferscope.app.components import select, tag
from waferscope.data.synthetic_fab import PARAMETERS, TOOLS
from waferscope.ml.train import nearest_wafers
from waferscope.pipeline import Workspace, synthetic_workspace, wm811k_workspace


def load_workspaces() -> dict[str, Workspace]:
    found = {"synthetic": synthetic_workspace()}
    real = wm811k_workspace()
    if real is not None:
        found["wm811k"] = real
    return found


def filter_wafers(ws: Workspace, label: str, predicted: str, show: str, lot: str):
    w = ws.wafers
    keep = w["label"].notna()
    for column, value in (("label", label), ("predicted", predicted), ("lot", lot)):
        if value != "All":
            keep &= w[column] == value
    if show == "wrong":
        keep &= w["label"] != w["predicted"]
    elif show == "unsure":
        keep &= w["confidence"] < 0.6
    return w.index[keep].to_numpy()


def create_app(workspaces: dict[str, Workspace] | None = None) -> Dash:
    spaces = workspaces or load_workspaces()
    app = Dash(__name__, title="WaferScope", suppress_callback_exceptions=True)
    default = "wm811k" if "wm811k" in spaces else "synthetic"
    sources = [{"label": space.name, "value": key} for key, space in spaces.items()]
    app.layout = html.Div(
        [
            dcc.Location(id="url"),
            html.Header(
                [html.H1("WaferScope"), html.Nav(id="nav", className="menu")], className="bar"
            ),
            html.Div(
                [
                    html.Div(
                        [html.Label("Data source"), html.Div(select(sources, default, "source"))],
                        className="source",
                    ),
                    html.Div(id="heading"),
                ],
                className="strip",
            ),
            html.Main(id="page", className="main"),
        ]
    )

    @app.callback(
        Output("nav", "children"),
        Output("heading", "children"),
        Output("page", "children"),
        Input("url", "pathname"),
        Input("source", "value"),
    )
    def show_page(path, source):
        path = path if path in pages.PAGES else "/"
        build = pages.PAGES[path][2]
        links = [
            dcc.Link(name, href=href, title=about, className="active" if href == path else "")
            for href, (name, about, _) in pages.PAGES.items()
        ]
        heading = tag(spaces[source].provenance)
        return links, heading, build(spaces[source])

    @app.callback(
        Output("ex-gallery", "figure"),
        Output("ex-count", "children"),
        Output("ex-page", "data"),
        Input("ex-label", "value"),
        Input("ex-pred", "value"),
        Input("ex-show", "value"),
        Input("ex-lot", "value"),
        Input("ex-prev", "n_clicks"),
        Input("ex-next", "n_clicks"),
        State("ex-page", "data"),
        State("source", "value"),
    )
    def update_gallery(label, predicted, show, lot, _prev, _next, page, source):
        ws = spaces[source]
        hits = filter_wafers(ws, label, predicted, show, lot)
        last = max(0, (len(hits) - 1) // pages.PAGE_SIZE)
        step = {"ex-prev": -1, "ex-next": 1}.get(ctx.triggered_id)
        page = 0 if step is None else min(max(page + step, 0), last)
        shown = hits[page * pages.PAGE_SIZE : (page + 1) * pages.PAGE_SIZE]
        w = ws.wafers
        titles = [f"{w['wafer_id'][i]}<br>{w['label'][i]} / {w['predicted'][i]}" for i in shown]
        figure = fg.gallery_figure([ws.maps[i] for i in shown], titles, [int(i) for i in shown])
        count = f"{len(hits):,} wafers, page {page + 1} of {last + 1} (label / predicted)"
        return figure, count, page

    @app.callback(
        Output("ex-selected", "data"), Input("ex-gallery", "clickData"), prevent_initial_call=True
    )
    def pick_wafer(click):
        return int(click["points"][0]["customdata"]) if click else no_update

    @app.callback(
        Output("ex-detail", "children"), Input("ex-selected", "data"), State("source", "value")
    )
    def show_wafer(index, source):
        ws = spaces[source]
        return pages.explorer_detail(ws, index, nearest_wafers(ws.features, index, 6))

    @app.callback(
        Output("y-body", "children"),
        Input("y-column", "value"),
        Input("y-subset", "value"),
        State("source", "value"),
    )
    def update_yield(column, subset, source):
        return pages.yield_body(spaces[source], column, subset)

    @app.callback(
        Output("spc-tool", "options"), Output("spc-tool", "value"), Input("spc-parameter", "value")
    )
    def tool_options(key):
        return ["All", *TOOLS[PARAMETERS[key].step]], "All"

    @app.callback(
        Output("spc-body", "children"),
        Input("spc-parameter", "value"),
        Input("spc-chart", "value"),
        Input("spc-tool", "value"),
        Input("spc-baseline", "value"),
        State("source", "value"),
    )
    def update_spc(key, kind, tool, baseline, source):
        if tool not in ("All", *TOOLS[PARAMETERS[key].step]):
            tool = "All"  # the tool list is still being refreshed for the new parameter
        return pages.spc_body(spaces[source], key, kind, tool, baseline)

    @app.callback(
        Output("v-body", "children"),
        Input("v-response", "value"),
        Input("v-step", "value"),
        State("source", "value"),
    )
    def update_variation(response, step, source):
        return pages.variation_body(spaces[source], response, step)

    return app

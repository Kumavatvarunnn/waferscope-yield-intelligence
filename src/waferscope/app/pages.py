"""Page layouts. Interactive parts are filled in by the callbacks in ``main.py``."""

from __future__ import annotations

import numpy as np
from dash import dcc, html

from waferscope.analytics import spc, variation, yields
from waferscope.app import figures as fg
from waferscope.app.components import field, graph, panel, readings, select, table, tag
from waferscope.data.synthetic_fab import PARAMETERS, PLANTED_CAUSES, PLANTED_CONFOUNDER, TOOLS
from waferscope.ml.train import coverage_curve, evaluate
from waferscope.pipeline import Workspace, load_report
from waferscope.provenance import Provenance as P
from waferscope.wafer import ALL_CLASSES, DEFECT_CLASSES, NONE_CLASS

STEPS = tuple(TOOLS)
STEP_NAMES = {"litho": "Litho", "etch": "Etch", "deposition": "Deposition", "cmp": "CMP"}
BASELINE_LOTS = 24
PAGE_SIZE = 18


def _q(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _no_process_data():
    return panel(
        "Not available for this dataset",
        html.P(
            "WM-811K publishes wafer maps, lot names and labels only. It has no tool IDs, "
            "timestamps or measurements, so this analysis cannot be done on it. Switch the "
            "data source to the synthetic fab to use this page."
        ),
        span=12,
    )


def overview(ws: Workspace):
    w = ws.wafers
    lots = w.groupby("lot", sort=False).agg(failed=("failed", "sum"), dies=("dies", "sum"))
    line_yield = 1 - w["failed"].sum() / w["dies"].sum()
    loss = yields.loss_pareto(w).set_index("source")
    top = loss.drop(index="Baseline (no pattern)").iloc[0]
    summary = readings(
        ("Wafers", f"{len(w):,}", f"{len(lots):,} lots"),
        ("Die yield", f"{100 * line_yield:.1f}%", ""),
        ("Patterned wafers", f"{100 * (w['label'] != NONE_CLASS).mean():.1f}%", "by label"),
        ("Largest pattern loss", str(top.name), f"{top['share_pct']:.1f}% of failed dies"),
        (
            "Classifier matches label",
            f"{100 * (w['label'] == w['predicted']).mean():.1f}%",
            "wafers not used in training",
        ),
    )
    kinds = (ws.provenance, P.CALCULATED)
    if ws.metrology is not None:
        chart, ratio = spc.p_chart(lots["failed"], lots["dies"], BASELINE_LOTS)
        main = panel(
            "Failed fraction by lot, Laney p' chart",
            graph(fg.control_chart(chart, list(lots.index), "Failed fraction", BASELINE_LOTS, 330)),
            kinds=kinds,
            span=8,
            note=f"Lots vary {ratio:.1f} times more than independent die failures would. "
            "Ordinary p-chart limits would be too tight.",
        )
    else:
        by_class = 100 * w.groupby("label")["yield"].median().sort_values()
        main = panel(
            "Median wafer yield by label",
            graph(
                fg.bars(
                    by_class.index,
                    by_class.values,
                    "%{y}: %{x:.1f}%",
                    "Median yield (%)",
                    text=[f"{v:.1f}" for v in by_class.values],
                    height=330,
                )
            ),
            kinds=kinds,
            span=8,
            note="No lot trend: WM-811K has no timestamps.",
        )
    rows = []
    for name, group in w.groupby("label"):
        rows.append(
            {
                "label": name,
                "wafers": len(group),
                "share": f"{100 * len(group) / len(w):.1f}",
                "lots": group["lot"].nunique(),
                "yield": f"{100 * (1 - group['failed'].sum() / group['dies'].sum()):.1f}",
                "loss": f"{loss['share_pct'].get(name, 0):.1f}" if name != NONE_CLASS else "n/a",
            }
        )
    rows.sort(key=lambda r: -r["wafers"])
    picks = [int(w.index[w["label"] == c][0]) for c in DEFECT_CLASSES if (w["label"] == c).any()][
        :8
    ]
    return html.Div(
        [
            summary,
            html.Div(
                [
                    main,
                    panel(
                        "Stacked map, % failed by position",
                        graph(fg.stacked_map(ws.maps, 330)),
                        kinds=kinds,
                        span=4,
                        note="Wafers with the most common die grid.",
                    ),
                    panel(
                        "Patterns",
                        table(
                            rows,
                            {
                                "label": "Label",
                                "wafers": "Wafers",
                                "share": "% of wafers",
                                "lots": "Lots affected",
                                "yield": "Die yield %",
                                "loss": "% of failed dies",
                            },
                        ),
                        kinds=kinds,
                        span=6,
                    ),
                    panel(
                        "First wafer of each pattern",
                        graph(
                            fg.gallery_figure(
                                [ws.maps[i] for i in picks],
                                [f"{w['label'][i]}<br>{w['wafer_id'][i]}" for i in picks],
                                picks,
                                columns=4,
                            )
                        ),
                        kinds=(ws.provenance,),
                        span=6,
                    ),
                ],
                className="grid",
            ),
        ]
    )


def explorer(ws: Workspace):
    present = [c for c in ALL_CLASSES if (ws.wafers["label"] == c).any()]
    first = int(np.flatnonzero(ws.wafers["label"] != NONE_CLASS)[0])
    return html.Div(
        [
            html.Div(
                [
                    field("Label", select(["All", *present], "All", "ex-label")),
                    field("Predicted class", select(["All", *ALL_CLASSES], "All", "ex-pred")),
                    field(
                        "Show",
                        select(
                            [
                                {"label": "All wafers", "value": "all"},
                                {"label": "Model disagrees with label", "value": "wrong"},
                                {"label": "Confidence below 60%", "value": "unsure"},
                            ],
                            "all",
                            "ex-show",
                        ),
                    ),
                    field("Lot", select(["All", *ws.wafers["lot"].unique()], "All", "ex-lot")),
                ],
                className="filters",
            ),
            dcc.Store(id="ex-page", data=0),
            dcc.Store(id="ex-selected", data=first),
            html.Div(
                [
                    panel(
                        "Wafer gallery",
                        graph(id="ex-gallery"),
                        html.Div(
                            [
                                html.Button("< Prev", id="ex-prev", className="step"),
                                html.Span(id="ex-count"),
                                html.Button("Next >", id="ex-next", className="step"),
                            ],
                            className="pager",
                        ),
                        kinds=(ws.provenance,),
                        span=12,
                        note="Click a wafer to inspect it below.",
                    ),
                    html.Div(id="ex-detail", className="grid", style={"gridColumn": "span 12"}),
                ],
                className="grid",
            ),
        ]
    )


def explorer_detail(ws: Workspace, index: int, neighbours: np.ndarray):
    row = ws.wafers.iloc[index]
    order = np.argsort(ws.proba[index])[::-1]
    p = 100 * ws.proba[index][order]
    similar = [ws.maps[i] for i in neighbours]
    titles = [f"{ws.wafers['wafer_id'][i]}<br>{ws.wafers['label'][i]}" for i in neighbours]
    return [
        panel(
            f"{row['wafer_id']}: labelled {row['label']}, yield {100 * row['yield']:.1f}%",
            graph(fg.wafer_figure(ws.maps[index])),
            kinds=(ws.provenance,),
        ),
        panel(
            f"Predicted {row['predicted']} ({100 * row['confidence']:.0f}%)",
            graph(
                fg.bars(
                    ws.classes[order],
                    p,
                    "%{y}: %{x:.1f}%",
                    "Model score (%)",
                    text=[f"{v:.0f}" for v in p],
                    height=400,
                )
            ),
            kinds=(P.MODEL,),
            note="Scores rank the classes. They are not calibrated probabilities.",
        ),
        panel(
            "Most similar wafers",
            graph(fg.gallery_figure(similar, titles, [int(i) for i in neighbours])),
            kinds=(P.CALCULATED,),
            span=12,
            note="Nearest neighbours in standardised feature space. Similar maps suggest, but "
            "do not prove, a shared origin.",
        ),
    ]


def classifier(ws: Workspace):
    y, pred, lots = (ws.wafers[c].to_numpy(str) for c in ("label", "predicted", "lot"))
    result = evaluate(y, pred, lots)
    result["coverage_curve"] = coverage_curve(y, ws.proba, ws.classes)
    blocks = [_scores(result, ws.provenance, f"{ws.name}: wafers shown in this app")]
    real = load_report("wm811k_metrics")
    if real:
        blocks.insert(
            0,
            html.Div(
                [
                    _scores(real["test"], P.REAL, "WM-811K experiment: all held-out lots"),
                    _split_comparison(real),
                ],
                id="real-results",
            ),
        )
    return html.Div(blocks)


def _split_comparison(report: dict):
    rows = []
    for key, name in (
        ("test", "Whole lots held out (headline)"),
        ("random_wafer_split", "Random wafers held out"),
        ("published_split", "Training/Test labels in the dataset"),
    ):
        r = report[key]
        rows.append(
            {
                "name": name,
                "f1": f"{r['macro_f1']:.3f}",
                "ci": "{:.3f} to {:.3f}".format(*r["macro_f1_ci95"]),
                "acc": f"{r['accuracy']:.3f}",
                "shared": f"{100 * r.get('test_wafers_from_training_lots', 0.0):.0f}%",
            }
        )
    return html.Div(
        panel(
            "Same model, three ways of splitting",
            table(
                rows,
                {
                    "name": "Split",
                    "f1": "Macro-F1",
                    "ci": "95% interval",
                    "acc": "Accuracy",
                    "shared": "Test wafers from training lots",
                },
            ),
            kinds=(P.REAL, P.MODEL),
            span=12,
            note="A random split puts wafers of one lot on both sides. A clearly higher score "
            "there would suggest leakage. The published split tests on other lots with a very "
            "different mix of classes, which makes it harder.",
        ),
        className="grid",
        style={"marginBottom": "8px"},
    )


def _scores(r: dict, source: P, title: str):
    matrix = np.array(r["confusion_matrix"], float)
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    rows = [
        {
            "class": c,
            "precision": f"{m['precision']:.3f}",
            "recall": f"{m['recall']:.3f}",
            "f1": f"{m['f1']:.3f}",
            "support": m["support"],
        }
        for c, m in r["per_class"].items()
    ]
    text = [[f"{int(v):,}" if v else "" for v in row] for row in matrix]
    note = (
        "Synthetic wafers only. These scores show that the pipeline works. They do not "
        "predict accuracy on real wafers."
        if source is P.SYNTHETIC
        else "Accuracy is dominated by the pattern-free class, so judge the model by macro-F1 and "
        "the class-wise values."
    )
    return html.Div(
        [
            html.Div([title, tag(source)], className="section"),
            readings(
                (
                    "Macro-F1",
                    f"{r['macro_f1']:.3f}",
                    "95% interval {:.3f} to {:.3f}".format(*r["macro_f1_ci95"]),
                ),
                ("Balanced accuracy", f"{r['balanced_accuracy']:.3f}", ""),
                ("Accuracy", f"{r['accuracy']:.3f}", ""),
                ("Test wafers", f"{r['n_wafers']:,}", f"{r['n_lots']:,} lots"),
            ),
            html.Div(
                [
                    panel(
                        "Confusion matrix",
                        graph(
                            fg.heat(
                                share,
                                r["classes"],
                                r["classes"],
                                text,
                                "label %{y}<br>predicted %{x}<br>%{z:.1%} of the label",
                                x_title="Predicted",
                                y_title="Label",
                            )
                        ),
                        kinds=(source, P.MODEL),
                        note="Numbers are wafers. Colour is the share of each label row.",
                    ),
                    panel(
                        "Class-wise results",
                        table(
                            rows,
                            {
                                "class": "Class",
                                "precision": "Precision",
                                "recall": "Recall",
                                "f1": "F1",
                                "support": "Wafers",
                            },
                        ),
                        kinds=(source, P.MODEL),
                        note=note,
                    ),
                    panel(
                        "Automatic decisions versus manual review",
                        graph(fg.coverage(r["coverage_curve"])),
                        kinds=(P.MODEL,),
                        span=12,
                        note="Raising the confidence threshold sends more wafers to a person "
                        "and leaves fewer mistakes among the automatic ones.",
                    ),
                ],
                className="grid",
            ),
        ],
        style={"marginBottom": "8px"},
    )


def yield_page(ws: Workspace):
    return html.Div(
        [
            html.Div(
                [
                    field(
                        "Classes from",
                        select(
                            [
                                {"label": "Labels", "value": "label"},
                                {"label": "Model predictions", "value": "predicted"},
                            ],
                            "label",
                            "y-column",
                        ),
                    ),
                    field(
                        "Wafers in yield model",
                        select(
                            [
                                {"label": "All wafers", "value": "all"},
                                {"label": "Pattern-free only", "value": "none"},
                            ],
                            "all",
                            "y-subset",
                        ),
                    ),
                ],
                className="filters",
            ),
            html.Div(id="y-body", className="grid"),
        ]
    )


def yield_body(ws: Workspace, column: str, subset: str):
    w = ws.wafers
    chosen = np.arange(len(w)) if subset == "all" else np.flatnonzero(w[column] == NONE_CLASS)
    windows = yields.windowed_yield([ws.maps[i] for i in chosen])
    fits = yields.fit_yield_models(windows)
    names = {"poisson": "Poisson", "murphy": "Murphy", "negative_binomial": "Negative binomial"}
    rows = [
        {
            "model": names[k],
            "density": f"{v['density']:.4f}",
            "alpha": f"{v['alpha']:.2f}" if v["alpha"] else "n/a",
            "rmse": f"{100 * v['rmse']:.2f}",
        }
        for k, v in fits.items()
    ]
    table_ = yields.loss_pareto(w, column)
    loss_rows = [
        {
            "source": r.source,
            "wafers": int(r.wafers),
            "lost": f"{r.lost_dies:,.0f}",
            "loss": f"{r.yield_loss_pct:.2f}",
            "share": f"{r.share_pct:.1f}",
        }
        for r in table_.itertuples()
    ]
    kinds = (ws.provenance, P.CALCULATED) + ((P.MODEL,) if column == "predicted" else ())
    return [
        panel(
            "Yield-loss Pareto",
            graph(fg.pareto(table_)),
            kinds=kinds,
            span=12,
            note="Failures above the pattern-free baseline are booked to the wafer's pattern. "
            "This accounts for where dies are lost. It does not say why. A negative bar means that "
            "those wafers fail less than the average pattern-free wafer, which can happen when "
            "products are mixed.",
        ),
        panel(
            "Yield versus die area",
            graph(fg.yield_models(windows, fits)),
            kinds=kinds,
            note="Blocks of neighbouring dies stand in for larger dies. If yield falls more "
            "slowly than the Poisson curve, failures are clustered.",
        ),
        panel(
            "Yield model fits",
            table(
                rows,
                {
                    "model": "Model",
                    "density": "Defects per die area",
                    "alpha": "Clustering alpha",
                    "rmse": "Error (yield points)",
                },
            ),
            kinds=(P.CALCULATED,),
            note="Alpha below about 2 means strong clustering. A large alpha approaches "
            "the Poisson model. The fits are descriptive: blocks reuse the same dies.",
        ),
        panel(
            "Loss by source",
            table(
                loss_rows,
                {
                    "source": "Source",
                    "wafers": "Wafers",
                    "lost": "Dies lost",
                    "loss": "Yield points lost",
                    "share": "% of failed dies",
                },
            ),
            kinds=kinds,
            span=12,
        ),
    ]


def spc_page(ws: Workspace):
    if ws.metrology is None:
        return _no_process_data()
    return html.Div(
        [
            html.Div(
                [
                    field(
                        "Parameter",
                        select(
                            [{"label": p.label, "value": k} for k, p in PARAMETERS.items()],
                            "etch_depth_nm",
                            "spc-parameter",
                        ),
                    ),
                    field(
                        "Chart of lot means",
                        select(
                            [
                                {"label": "Individuals", "value": "individuals"},
                                {"label": "EWMA (small shifts)", "value": "ewma"},
                                {"label": "X-bar (within-lot limits)", "value": "xbar"},
                            ],
                            "individuals",
                            "spc-chart",
                        ),
                    ),
                    field("Tool", select(["All"], "All", "spc-tool")),
                    field("Baseline lots", select([12, 24, 36], BASELINE_LOTS, "spc-baseline")),
                ],
                className="filters",
            ),
            html.Div(id="spc-body", className="grid"),
        ]
    )


def spc_body(ws: Workspace, key: str, kind: str, tool: str, baseline: int):
    par = PARAMETERS[key]
    data = ws.metrology[ws.metrology["parameter"] == key]
    if tool != "All":
        data = data[data["tool"] == tool]
    lots = list(data["lot"].unique())
    if len(lots) < 4:
        return [panel("Too few lots", html.P("Choose another tool."), span=12)]
    # The lot is the subgroup; each row holds all wafers and sites of one lot.
    groups = np.stack([g["value"].to_numpy() for _, g in data.groupby("lot", sort=False)])
    k = min(baseline, len(lots) // 2) if tool != "All" else baseline
    xbar, s_chart = spc.xbar_s(groups, k)
    chart = {
        "xbar": lambda: xbar,
        "ewma": lambda: spc.ewma(groups.mean(axis=1), k),
        "individuals": lambda: spc.individuals(groups.mean(axis=1), k),
    }[kind]()
    cap = spc.capability(groups[:k], par.lsl, par.usl)
    cap_all = spc.capability(groups, par.lsl, par.usl)
    names = {
        "cp": "Cp",
        "cpk": "Cpk",
        "pp": "Pp",
        "ppk": "Ppk",
        "observed_ppm": "Sites out of spec (ppm)",
    }
    rows = [
        {"index": label, "base": f"{cap[i]:,.2f}", "all": f"{cap_all[i]:,.2f}"}
        for i, label in names.items()
    ]
    first = f"First signal at {lots[chart.flagged[0]]}. " if chart.flagged else "No signals. "
    advice = {
        "xbar": "These limits use within-lot spread only. Normal lot-to-lot variation is therefore "
        "flagged as well, which is why this chart alarms so often.",
        "ewma": "EWMA averages recent lots, so it reacts to small lasting shifts.",
        "individuals": "Limits come from the moving range of baseline lot means. With several run "
        "rules active, an occasional false alarm is expected.",
    }[kind]
    kinds = (P.SYNTHETIC, P.CALCULATED)
    return [
        panel(
            f"{par.label}: lot mean",
            graph(fg.control_chart(chart, lots, f"{par.label} ({par.unit})", k, 380)),
            kinds=kinds,
            span=12,
            note=first + advice,
        ),
        panel(
            "Spread within each lot (S chart)",
            graph(fg.control_chart(s_chart, lots, f"Std. dev. ({par.unit})", k)),
            kinds=kinds,
        ),
        panel(
            "Process capability",
            table(rows, {"index": "Index", "base": "Baseline lots", "all": "All lots"}),
            kinds=kinds,
            note=f"Spec limits {par.lsl:g} to {par.usl:g} {par.unit} are illustrative. Cp and "
            "Cpk use within-lot spread, Pp and Ppk use total spread. The values mean little if "
            "the chart above shows an unstable process.",
        ),
    ]


def variation_page(ws: Workspace):
    if ws.metrology is None:
        return _no_process_data()
    responses = [{"label": "Failed dies (%)", "value": "loss_pct"}]
    responses += [
        {"label": f"{c} wafers (%)", "value": c}
        for c in DEFECT_CLASSES
        if (ws.wafers["label"] == c).any()
    ]
    return html.Div(
        [
            html.Div(
                [
                    field("Response", select(responses, "Edge-Ring", "v-response")),
                    field(
                        "Tools shown",
                        select(
                            [{"label": v, "value": k} for k, v in STEP_NAMES.items()],
                            "etch",
                            "v-step",
                        ),
                    ),
                ],
                className="filters",
            ),
            html.Div(id="v-body", className="grid"),
            html.Div(
                panel(
                    "Check the analysis against the planted causes",
                    html.Details(
                        [
                            html.Summary("Show what was planted in the synthetic data"),
                            html.Ul(
                                [
                                    html.Li(f"{c['cause']} (lots: {c['lots']}). {c['effect']}.")
                                    for c in PLANTED_CAUSES
                                ]
                                + [html.Li(PLANTED_CONFOUNDER)],
                                className="facts",
                            ),
                        ]
                    ),
                    kinds=(P.SYNTHETIC,),
                    span=12,
                    note="Real fabs have no answer sheet. A suspect must be confirmed by a "
                    "controlled experiment such as a split lot.",
                ),
                className="grid",
                style={"marginTop": "8px"},
            ),
        ]
    )


def variation_body(ws: Workspace, response: str, step: str):
    lots = variation.lot_table(ws.wafers, STEPS)
    name = "Failed dies (%)" if response == "loss_pct" else f"{response} wafers (%)"
    if response != "loss_pct":
        lots[response] = variation.class_rate(ws.wafers, response)
    ranking = variation.tool_commonality(lots, response, STEPS)
    rows = [
        {
            "step": STEP_NAMES[r.step],
            "tool": r.worst_tool,
            "gap": f"{r.gap:.1f}",
            "raw": _q(r.q_one_factor),
            "adj": _q(r.q_adjusted_model),
            "r2": f"{100 * r.partial_r2:.1f}%",
        }
        for r in ranking.itertuples()
    ]
    top = ranking.iloc[0]
    if top["q_adjusted_model"] < 0.10:
        verdict = (
            f"{STEP_NAMES[top['step']]} has the strongest link to this response after adjusting "
            f"for the other steps, and {top['worst_tool']} is its worst tool. Hypothesis to "
            "test: compare its lots with a split-lot experiment."
        )
    else:
        verdict = (
            "No step stands out after adjustment. A problem that affects only some lots can "
            "be diluted here, so check the SPC page as well."
        )
    corr = variation.parameter_correlation(ws.wafers, ws.metrology, lots[response])
    corr_rows = [
        {"p": PARAMETERS[r.parameter].label, "rho": f"{r.rho:+.2f}", "q": _q(r.q_value)}
        for r in corr.itertuples()
    ]
    comps = {
        PARAMETERS[k].label: variation.variance_components(g).set_index("source")["share_pct"]
        for k, g in ws.metrology.groupby("parameter")
    }
    sources = list(next(iter(comps.values())).index)
    shares = [[c[s] / 100 for s in sources] for c in comps.values()]
    tied = variation.confounding_matrix(lots, STEPS)
    titles = [STEP_NAMES[s] for s in STEPS]
    kinds = (P.SYNTHETIC, P.CALCULATED)
    return [
        panel(
            "Process steps ranked by association",
            table(
                rows,
                {
                    "step": "Step",
                    "tool": "Worst tool",
                    "gap": "Gap between tools",
                    "raw": "q, one step at a time",
                    "adj": "q, adjusted for other steps",
                    "r2": "Variation explained",
                },
            ),
            kinds=(*kinds, P.HYPOTHESIS),
            span=12,
            note=verdict,
        ),
        panel(
            f"{name} by {STEP_NAMES[step]} tool",
            graph(fg.tool_strip(lots, step, response, name)),
            kinds=kinds,
        ),
        panel(
            "Are tool choices tied together?",
            graph(
                fg.heat(
                    tied.to_numpy(),
                    titles,
                    titles,
                    [[f"{v:.2f}" for v in row] for row in tied.to_numpy()],
                    "%{y} and %{x}<br>Cramer's V %{z:.2f}",
                    height=340,
                )
            ),
            kinds=kinds,
            note="High values off the diagonal mean two steps are routed together. A harmless "
            "tool can then look guilty in the one-step column above.",
        ),
        panel(
            "Measurements that move with the response",
            table(corr_rows, {"p": "Parameter (lot mean)", "rho": "Spearman rho", "q": "q"}),
            kinds=kinds,
            note="Correlation shows that two things move together. It does not "
            "show that one causes the other.",
        ),
        panel(
            "Where the variation comes from",
            graph(
                fg.heat(
                    shares,
                    sources,
                    list(comps),
                    [[f"{100 * v:.0f}%" for v in row] for row in shares],
                    "%{y}<br>%{x}: %{z:.1%}",
                    height=300,
                ).update_layout(margin_l=190)
            ),
            kinds=kinds,
            note="Share of variance from a nested random-effects model. Lot-to-lot "
            "includes drifts and shifts.",
        ),
    ]


def about(ws: Workspace):
    summary = load_report("wm811k_summary")
    facts = [
        html.Li(
            "811,457 wafer maps from 46,393 lots, about 20% labelled by experts "
            "(published description, not checked here)."
        )
    ]
    if summary:
        facts = [
            html.Li(
                f"{summary['wafers']:,} wafer maps from {summary['lots']:,} lots "
                "(counted from the file)."
            ),
            html.Li(
                f"{summary['labelled']:,} labelled wafers, of which "
                f"{summary['with_pattern']:,} show a defect pattern."
            ),
            html.Li(f"{summary['distinct_grid_shapes']:,} different die-grid shapes."),
        ]
    return html.Div(
        [
            panel(
                "How to read the labels",
                html.Ul([html.Li([tag(k), ": ", k.description]) for k in P], className="facts"),
            ),
            panel(
                "WM-811K",
                html.Ul(facts, className="facts"),
                kinds=(P.REAL,),
                note="Wu, Jang and Chen, IEEE Transactions on Semiconductor Manufacturing 28(1), "
                "2015. The dataset is not included in this project.",
            ),
            panel(
                "Limits of this project",
                html.Ul(
                    [
                        html.Li("Process data is simulated. No fab result is claimed."),
                        html.Li(
                            "Labels are expert opinions about map shape, not confirmed causes."
                        ),
                        html.Li("Each wafer gets one class. Mixed patterns are not handled."),
                        html.Li(
                            "Statistical association ranks suspects. It does not prove a cause."
                        ),
                    ],
                    className="facts",
                ),
                span=12,
            ),
        ],
        className="grid",
    )


PAGES = {
    "/": ("Overview", "Yield, defect patterns and lot trend at a glance.", overview),
    "/wafers": ("Wafer explorer", "Browse wafer maps and see what the classifier says.", explorer),
    "/classifier": (
        "Defect classifier",
        "How well patterns are recognised, class by class.",
        classifier,
    ),
    "/yield": (
        "Yield and Pareto",
        "Which patterns cost the most dies, and how clustered the failures are.",
        yield_page,
    ),
    "/spc": ("Process control", "Control charts and capability for inline measurements.", spc_page),
    "/variation": (
        "Process variation",
        "Which tools and measurements go together with defects.",
        variation_page,
    ),
    "/about": ("Data and limits", "Where the numbers come from and what they cannot show.", about),
}

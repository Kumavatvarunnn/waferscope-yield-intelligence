"""Plotly figure builders. Pure functions: data in, figure out."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from waferscope.analytics.spc import RULES, Chart
from waferscope.wafer import FAIL, NO_DIE

INK, MUTED, GRID, SURFACE = "#1c1f1e", "#565b58", "#e4e5e0", "#ffffff"
BLUE, ORANGE, GREEN, CRITICAL, NEUTRAL = "#1f5a8c", "#c4570a", "#1f9461", "#b3261e", "#a3a7a1"
PASS_COLOUR = "#c3d6bd"
BLUES = [[0, "#f6f8f9"], [0.25, "#bfd3e2"], [0.5, "#6f9fc4"], [0.75, "#2f6b9c"], [1, "#12385a"]]
WAFER_SCALE = [[0, PASS_COLOUR], [0.5, PASS_COLOUR], [0.5, CRITICAL], [1, CRITICAL]]


AXIS = dict(automargin=True, title=dict(font_size=13, standoff=8))
TEMPLATE = go.layout.Template(layout=dict(xaxis=AXIS, yaxis=AXIS))


def style(fig: go.Figure, height: int = 340, **layout) -> go.Figure:
    fig.update_layout(
        height=height,
        template=TEMPLATE,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="'Source Sans 3', Arial, sans-serif", size=13, color=INK),
        margin=dict(l=54, r=14, t=26, b=40),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=GRID),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title_text=""),
        **layout,
    )
    # A closed frame with outside ticks, as in most statistics packages.
    frame = dict(
        showline=True,
        mirror=True,
        linecolor="#6d726e",
        linewidth=1,
        zeroline=False,
        ticks="outside",
        ticklen=4,
        tickcolor="#6d726e",
    )
    fig.update_xaxes(showgrid=False, **frame)
    fig.update_yaxes(gridcolor=GRID, **frame)
    return fig


def empty(message: str, height: int = 340) -> go.Figure:
    fig = style(go.Figure(), height)
    fig.add_annotation(text=message, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    return fig.update_xaxes(visible=False).update_yaxes(visible=False)


def _wafer_z(wafer_map: np.ndarray) -> np.ndarray:
    z = (wafer_map == FAIL).astype(float)
    z[wafer_map == NO_DIE] = np.nan
    return z


def wafer_figure(wafer_map: np.ndarray, height: int = 400) -> go.Figure:
    z = _wafer_z(wafer_map)
    state = np.where(z == 1, "failed", "passed")
    fig = go.Figure(
        go.Heatmap(
            z=z,
            customdata=state,
            colorscale=WAFER_SCALE,
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=1,
            ygap=1,
            hoverongaps=False,
            hovertemplate="column %{x}, row %{y}<br>die %{customdata}<extra></extra>",
        )
    )
    for name, colour in (("Passed die", PASS_COLOUR), ("Failed die", CRITICAL)):
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="markers",
            name=name,
            marker=dict(symbol="square", size=11, color=colour),
        )
    style(fig, height)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    # Dies are rectangular, so stretch the grid until the wafer is round.
    fig.update_xaxes(visible=False, range=[-0.5, z.shape[1] - 0.5], constrain="domain")
    return fig.update_yaxes(
        visible=False,
        range=[z.shape[0] - 0.5, -0.5],
        scaleanchor="x",
        scaleratio=z.shape[1] / z.shape[0],
        constrain="domain",
    )


def gallery_figure(maps: list, titles: list[str], ids: list[int], columns: int = 6) -> go.Figure:
    """Small multiples. ``customdata`` carries the wafer index, so a click selects the wafer."""
    if not maps:
        return empty("No wafers match these filters")
    rows = -(-len(maps) // columns)
    fig = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=titles,
        horizontal_spacing=0.015,
        vertical_spacing=0.3 / rows if rows > 1 else 0,
    )
    for k, (wafer_map, title, wafer_index) in enumerate(zip(maps, titles, ids, strict=True)):
        fig.add_trace(
            go.Heatmap(
                z=_wafer_z(wafer_map),
                colorscale=WAFER_SCALE,
                zmin=0,
                zmax=1,
                showscale=False,
                customdata=np.full(wafer_map.shape, wafer_index),
                hoverongaps=False,
                hovertemplate=title + "<br>click to inspect<extra></extra>",
            ),
            row=k // columns + 1,
            col=k % columns + 1,
        )
    style(fig, 40 + 165 * rows)
    fig.update_layout(margin=dict(l=5, r=5, t=36, b=5))
    fig.update_annotations(font=dict(size=11, color=MUTED))
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, autorange="reversed", constrain="domain")
    for k, wafer_map in enumerate(maps):
        n_rows, n_cols = wafer_map.shape
        fig.update_yaxes(
            scaleanchor=f"x{k + 1}" if k else "x",
            scaleratio=n_cols / n_rows,
            row=k // columns + 1,
            col=k % columns + 1,
        )
    return fig


def stacked_map(maps: list[np.ndarray], height: int = 340) -> go.Figure:
    """Failure rate at each die position over many wafers with the most common grid."""
    if not maps:
        return empty("No wafers selected", height)
    shapes = pd.Series([m.shape for m in maps])
    shape = shapes.mode().iloc[0]
    same = np.stack([m for m in maps if m.shape == shape])
    die = (same != NO_DIE).sum(axis=0)
    rate = np.where(die > 0, 100 * (same == FAIL).sum(axis=0) / np.maximum(die, 1), np.nan)
    fig = go.Figure(
        go.Heatmap(
            z=rate,
            colorscale=BLUES,
            zmin=0,
            hoverongaps=False,
            colorbar=dict(title="% failed", thickness=10, outlinewidth=0),
            hovertemplate="column %{x}, row %{y}<br>%{z:.1f}% failed<extra></extra>",
        )
    )
    style(fig, height)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=shape[0] / shape[1])
    return fig.update_yaxes(visible=False, autorange="reversed")


def bars(labels, values, hover: str, x_title: str, colour=BLUE, text=None, height=340) -> go.Figure:
    """Horizontal bars, first item on top."""
    fig = go.Figure(
        go.Bar(
            x=values,
            y=[str(v) for v in labels],
            orientation="h",
            marker_color=colour,
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=hover + "<extra></extra>",
        )
    )
    style(fig, height, bargap=0.35)
    fig.update_layout(margin=dict(l=130, r=50, t=20, b=44))
    fig.update_xaxes(title=x_title, showgrid=True, gridcolor=GRID)
    return fig.update_yaxes(autorange="reversed", showgrid=False)


def control_chart(
    chart: Chart, labels: list[str], y_title: str, baseline: int | None = None, height: int = 300
) -> go.Figure:
    """Values with labelled limits. Signals are red squares marked with the rule number."""
    x = np.arange(len(chart.values))
    fig = go.Figure()
    limit = dict(color=CRITICAL, width=1)
    for name, values in (("UCL", chart.ucl), ("LCL", chart.lcl)):
        fig.add_scatter(
            x=x, y=values, mode="lines", line=limit, hovertemplate=name + " %{y:.4g}<extra></extra>"
        )
    fig.add_scatter(
        x=x,
        y=np.full(len(x), chart.centre),
        mode="lines",
        line=dict(color=GREEN, width=1),
        hovertemplate="mean %{y:.4g}<extra></extra>",
    )
    for name, value in (("UCL", chart.ucl[-1]), ("Mean", chart.centre), ("LCL", chart.lcl[-1])):
        fig.add_annotation(
            x=1,
            xref="paper",
            xanchor="left",
            xshift=5,
            y=value,
            text=f"{name}={value:.4g}",
            showarrow=False,
            font=dict(size=12),
        )
    if baseline and baseline < len(x):
        fig.add_vline(x=baseline - 0.5, line=dict(color=MUTED, width=1, dash="dash"))
        fig.add_annotation(
            x=baseline - 0.5,
            y=1,
            yref="paper",
            yanchor="bottom",
            xanchor="right",
            text="limits set from these lots",
            showarrow=False,
            font=dict(size=12, color=MUTED),
        )
    fig.add_scatter(
        x=x,
        y=chart.values,
        mode="lines+markers",
        customdata=labels,
        line=dict(color=BLUE, width=1.2),
        marker=dict(size=5),
        hovertemplate="%{customdata}<br>%{y:.4g}<extra></extra>",
    )
    if chart.flagged:
        i = chart.flagged
        limits_only = chart.name == "EWMA"
        why = [
            "Beyond the EWMA limit"
            if limits_only
            else "<br>".join(f"Rule {r}: {RULES[r]}" for r in chart.violations[k])
            for k in i
        ]
        fig.add_scatter(
            x=i,
            y=chart.values[i],
            customdata=why,
            mode="markers" if limits_only else "markers+text",
            text=[str(chart.violations[k][0]) for k in i],
            textposition="top center",
            textfont=dict(color=CRITICAL, size=12),
            marker=dict(color=CRITICAL, size=7, symbol="square"),
            hovertemplate="%{customdata}<extra></extra>",
        )
    style(fig, height, showlegend=False)
    fig.update_layout(margin=dict(r=92))
    ticks = x[:: max(1, len(x) // 10)]
    fig.update_xaxes(tickvals=ticks, ticktext=[labels[t] for t in ticks], range=[-1, len(x)])
    return fig.update_yaxes(title=y_title, showgrid=False)


def pareto(table: pd.DataFrame, height: int = 360) -> go.Figure:
    """Bars and cumulative line share one axis: percent of all failed dies."""
    fig = go.Figure()
    is_base = table["source"].str.startswith("Baseline")
    for part, name, colour in (
        (table[is_base], "Baseline loss", NEUTRAL),
        (table[~is_base], "Loss booked to a pattern", BLUE),
    ):
        fig.add_bar(
            x=part["source"],
            y=part["share_pct"],
            name=name,
            marker_color=colour,
            text=[f"{v:.1f}" for v in part["share_pct"]],
            textposition="inside" if name.startswith("Baseline") else "outside",
            textfont_color=INK,
            customdata=part[["wafers", "lost_dies"]],
            hovertemplate="%{x}<br>%{y:.1f}% of failed dies<br>%{customdata[1]:,.0f} dies on "
            "%{customdata[0]:,} wafers<extra></extra>",
        )
    fig.add_scatter(
        x=table["source"],
        y=table["cumulative_pct"],
        name="Cumulative",
        mode="lines+markers",
        line=dict(color=ORANGE, width=2),
        marker=dict(size=7),
        hovertemplate="%{x}<br>cumulative %{y:.1f}%<extra></extra>",
    )
    style(fig, height, bargap=0.35, barmode="overlay")
    fig.update_xaxes(categoryorder="array", categoryarray=list(table["source"]))
    return fig.update_yaxes(title="% of failed dies", rangemode="tozero")


def yield_models(windows: pd.DataFrame, fits: dict, height: int = 360) -> go.Figure:
    fig = go.Figure()
    names = {
        "poisson": ("Poisson", ORANGE, "dot"),
        "murphy": ("Murphy", GREEN, "dash"),
        "negative_binomial": ("Negative binomial", BLUE, "solid"),
    }
    for key, (name, colour, dash) in names.items():
        fig.add_scatter(
            x=windows["area"],
            y=100 * np.array(fits[key]["fitted"]),
            mode="lines",
            name=name,
            line=dict(color=colour, width=2, dash=dash),
            hovertemplate=name + " %{y:.1f}%<extra></extra>",
        )
    fig.add_scatter(
        x=windows["area"],
        y=100 * windows["yield"],
        mode="markers",
        name="Observed",
        marker=dict(color=INK, size=9, line=dict(color=SURFACE, width=2)),
        hovertemplate="observed %{y:.1f}%<extra></extra>",
    )
    style(fig, height, hovermode="x unified")
    fig.update_xaxes(title="Block area (dies)")
    return fig.update_yaxes(title="Block yield (%)", range=[0, 102])


def heat(matrix, x, y, text, hover: str, height=420, x_title="", y_title="", zmax=1.0) -> go.Figure:
    z = np.asarray(matrix, float)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=BLUES,
            zmin=0,
            zmax=zmax,
            showscale=False,
            xgap=2,
            ygap=2,
            hovertemplate=hover + "<extra></extra>",
        )
    )
    # Annotated text lets each cell choose a legible ink.
    for i, row in enumerate(text):
        for j, value in enumerate(row):
            fig.add_annotation(
                x=x[j],
                y=y[i],
                text=value,
                showarrow=False,
                font=dict(size=11, color="#ffffff" if z[i, j] > 0.55 * zmax else INK),
            )
    style(fig, height)
    fig.update_layout(margin=dict(l=90, r=10, t=20, b=60))
    fig.update_xaxes(title=x_title, type="category")
    return fig.update_yaxes(title=y_title, autorange="reversed", showgrid=False, type="category")


def coverage(curve: list[dict], height: int = 340) -> go.Figure:
    rows = [r for r in curve if r["accuracy"] is not None]
    fig = go.Figure(
        go.Scatter(
            x=[100 * r["coverage"] for r in rows],
            y=[100 * r["accuracy"] for r in rows],
            customdata=[r["threshold"] for r in rows],
            mode="lines+markers",
            line=dict(color=BLUE, width=2),
            marker=dict(size=7),
            hovertemplate="threshold %{customdata}<br>%{x:.1f}% decided automatically<br>"
            "%{y:.1f}% of those correct<extra></extra>",
        )
    )
    style(fig, height)
    fig.update_xaxes(title="Wafers decided automatically (%)", autorange="reversed")
    return fig.update_yaxes(title="Accuracy on those wafers (%)")


def tool_strip(lots: pd.DataFrame, step: str, response: str, y_title: str, height=340) -> go.Figure:
    """Every lot as a dot, grouped by tool, with the group mean marked."""
    fig = go.Figure()
    tools = sorted(lots[step].unique())
    jitter = np.random.default_rng(0).uniform(-0.16, 0.16, len(lots))
    position = lots[step].map({t: i for i, t in enumerate(tools)}).to_numpy() + jitter
    fig.add_scatter(
        x=position,
        y=lots[response],
        mode="markers",
        name="One lot",
        customdata=lots.index,
        marker=dict(color=BLUE, size=8, opacity=0.6, line=dict(color=SURFACE, width=1)),
        hovertemplate="%{customdata}<br>%{y:.1f}<extra></extra>",
    )
    means = lots.groupby(step)[response].mean().reindex(tools)
    fig.add_scatter(
        x=list(range(len(tools))),
        y=means,
        mode="markers+text",
        name="Tool mean",
        text=[f"{m:.1f}" for m in means],
        textposition="middle right",
        textfont=dict(color=INK),
        marker=dict(symbol="line-ew", size=46, line=dict(color=INK, width=3)),
        hovertemplate="mean %{y:.2f}<extra></extra>",
    )
    fig.update_traces(selector=dict(name="Tool mean"), textposition="top center")
    style(fig, height)
    fig.update_xaxes(
        tickvals=list(range(len(tools))), ticktext=tools, range=[-0.5, len(tools) - 0.5]
    )
    return fig.update_yaxes(title=y_title)

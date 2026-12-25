"""Small layout helpers shared by the pages."""

from dash import dcc, html

from waferscope.provenance import Provenance


def tag(kind: Provenance) -> html.Span:
    return html.Span(kind.label, className=f"tag tag-{kind.name.lower()}", title=kind.description)


def panel(title: str, *children, kinds=(), note: str | None = None, span: int = 6):
    """A framed pane that takes ``span`` of the 12 page columns."""
    head = html.Div(
        [html.H3(title), html.Div([tag(k) for k in kinds], className="tags")],
        className="panel-head",
    )
    body = [*children] + ([html.P(note, className="note")] if note else [])
    return html.Section(
        [head, html.Div(body, className="body")],
        className="panel",
        style={"gridColumn": f"span {span}"},
    )


def graph(figure=None, **kwargs) -> dcc.Graph:
    if figure is not None:
        kwargs["figure"] = figure
    return dcc.Graph(config={"displayModeBar": False}, **kwargs)


def readings(*items: tuple[str, str, str]) -> html.Dl:
    """One line of key values: ``(name, value, detail)``."""
    return html.Dl(
        [
            html.Div([html.Dt(name), html.Dd([value, html.Small(detail)])])
            for name, value, detail in items
        ],
        className="readings",
    )


def field(label: str, control) -> html.Div:
    return html.Div([html.Label(label), html.Div(control)], className="field")


def select(options, value, id, clearable=False) -> dcc.Dropdown:
    return dcc.Dropdown(options=options, value=value, id=id, clearable=clearable)


def _is_number(value) -> bool:
    """True for numbers and for numbers already formatted as text, such as ``1,234`` or ``5%``."""
    text = str(value).strip("<>+-%")
    return value == "n/a" or text.replace(",", "").replace(".", "", 1).isdigit()


def table(rows: list[dict], columns: dict[str, str]) -> html.Div:
    numeric = {c for c in columns if rows and all(_is_number(r.get(c)) for r in rows)}

    def cell(kind, column, content):
        return kind(content, className="num" if column in numeric else "")

    def text(value) -> str:
        return f"{value:,}" if isinstance(value, int) else str(value)

    head = html.Thead(html.Tr([cell(html.Th, c, name) for c, name in columns.items()]))
    body = html.Tbody([html.Tr([cell(html.Td, c, text(r[c])) for c in columns]) for r in rows])
    return html.Div(html.Table([head, body], className="data"), className="scroll")

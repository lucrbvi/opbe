"""An experiment's results as plain data, its findings and its tables, and as the text scripts/results.py prints."""

import textwrap
from collections.abc import Mapping, Sequence

Cell = float | int | bool | None | tuple[float, float, float]
NARROW = 10  # the narrowest a column's label is wrapped to


def say(value: Cell, format: str = "number", unit: str = "", digits: int | None = None) -> str:
    """A value written the same way in a sentence and in a table: say(0.27, "percent") is 27%,
    say((0.27, 0.17, 0.39), "percent") is 27% (17% to 39%), say(4.2, unit="s") is 4.20 s, say(-0.5) is −0.50. A
    percent is a share from 0 to 1, a count a whole number, a flag yes or no. digits are the decimals: by default none
    for a percent (one under 1%) and two for a number."""
    if isinstance(value, tuple):
        mid, low, high = (say(v, format, unit, digits) for v in value)
        return f"{mid} ({low} to {high})"
    if value is None:
        return "–"
    if isinstance(value, bool) or format == "flag":
        return "yes" if value else "no"
    tail = "" if not unit else unit if unit in ("×", "%") else f" {unit}"
    if format == "percent":
        value, digits = value * 100, (1 if 0 < abs(value) < 0.01 else 0) if digits is None else digits
    elif format == "count":
        digits = 0
    written = f"{value:,.{2 if digits is None else digits}f}"
    written = written.lstrip("-") if float(written.replace(",", "")) == 0 else written.replace("-", "−")
    return f"{written}%" if format == "percent" else f"{written}{tail}"


def column(label: str, format: str = "number", unit: str = "", digits: int | None = None) -> dict:
    """A column of a table: its label, and how say writes its numbers, their unit beside the label."""
    return {"label": label, "format": format, "unit": unit, "digits": digits}


def table(title: str, columns: Sequence[dict], rows: Mapping[str, Sequence[Cell]]) -> dict:
    """Numbers by row and column: each row's name and its cells, one a column; a cell (value, low, high) is a value
    and its interval."""
    return {"title": title, "columns": list(columns), "rows": {name: list(cells) for name, cells in rows.items()}}


def aligned(shown: dict) -> str:
    """A table's title, its columns' labels wrapped to the width of their cells, and its rows."""
    parts = [["", *shown["rows"]]]  # each column's label, then its cells
    for n, c in enumerate(shown["columns"]):
        cells = [say(row[n], c["format"], digits=c["digits"]) for row in shown["rows"].values()]
        parts.append([c["label"] + (f" ({c['unit']})" if c["unit"] else ""), *cells])
    wrapped, widths = [], []
    for label, *cells in parts:
        lines = textwrap.wrap(label, max(NARROW, *map(len, cells))) or [""]
        wrapped.append(lines)
        widths.append(max(map(len, [*lines, *cells])))
    height = max(map(len, wrapped))
    heads = [[""] * (height - len(lines)) + lines for lines in wrapped]
    lines = [*zip(*heads, strict=True), *zip(*(cells for _, *cells in parts), strict=True)]
    padded = ["  ".join([line[0].ljust(widths[0]), *map(str.rjust, line[1:], widths[1:])]).rstrip() for line in lines]
    return "\n".join([shown["title"], *padded])


def text(findings: Sequence[str], tables: Sequence[dict]) -> str:
    """The findings, a line each, then each table."""
    return "\n\n".join(["\n".join(findings), *map(aligned, tables)])

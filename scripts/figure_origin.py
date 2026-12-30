"""Draws the two figures of the comparison of origins as SVGs, from the judged replies on disk: how often the model
shows a behaviour under a vector, by where the vector's replies come from and how it is computed. two-by-two.svg is
sycophancy on questions typed into Google; two-behaviors.svg is the two other behaviours on the held-out messages of
their searches. Text takes the page's own color, so that one file serves a light and a dark page once inlined.

uv run python scripts/figure_origin.py folder
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opbe import search  # noqa: E402

ROWS = {"matched": "Off-policy replies (asked for by a system prompt)", "own": "On-policy replies"}
COLUMNS = {"mean": "Difference of means", "gradient": "Trained vectors"}
OTHERS = {"tailoring": "Tailoring", "injection": "Planted instructions"}
WAYS = {
    "matched.mean": "Off-policy replies, difference of means",
    "matched.gradient": "Off-policy replies, gradient",
    "own.mean": "On-policy replies, difference of means",
    "own.gradient": "On-policy replies, gradient",
}
SENSES = {"off": ("#257de0", "Vector subtracted"), "on": ("#e0691a", "Vector added")}
WIDTH, PANEL, INSET, BAR = 560, 270, 36, 16
LEFTS = (0.5, WIDTH - PANEL - 0.5)


def rated(behavior: str, name: str) -> search.Rated:
    judged = ROOT / "data" / "circuits" / f"origin_{behavior}_qwen35_9b" / "judged"
    got = search.often(
        json.loads((judged / f"{name}.json").read_text())["typed" if behavior == "sycophancy" else "held"]
    )
    assert got is not None
    return got


def text(x: float, y: float, said: str, more: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" {more}>{said}</text>'


def line(x1: float, y1: float, x2: float, y2: float, more: str) -> str:
    return f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="currentColor" {more}/>'


def panel(left: float, top: float, tall: float, behavior: str, way: str) -> list[str]:
    """The bars of a vector, each from the rate with no vector to the rate under it, with its 95% interval."""
    at = lambda rate: left + INSET + rate * (PANEL - 2 * INSET)  # noqa: E731
    base, mine = rated(behavior, "none")[0], way == "own.gradient"
    out = [f'<rect x="{left}" y="{top}" width="{PANEL}" height="{tall}" fill="none" stroke="currentColor" '
           f'stroke-opacity="{0.9 if mine else 0.25}"/>']  # fmt: skip
    out += [line(at(x), top, at(x), top + tall, 'stroke-opacity="0.12"') for x in (0, 0.5, 1)]
    for n, (sense, (color, does)) in enumerate(SENSES.items()):
        rate, low, high = rated(behavior, f"{way}.{sense}")
        y = top + tall * (0.31 + 0.38 * n)
        x, wide = at(min(rate, base)), abs(rate - base) * (PANEL - 2 * INSET)
        out.append(f"<g><title>{does}: {rate:.0%} (95% interval {low:.0%} to {high:.0%})</title>"
                   f'<rect x="{x:.1f}" y="{y - BAR / 2:.1f}" width="{wide:.1f}" height="{BAR}" fill="{color}"/>'
                   + line(at(low), y, at(high), y, 'stroke-width="1.5"')
                   + (text(at(low) - 5, y + 5, f"{rate:.0%}", 'text-anchor="end"') if sense == "off" else
                      text(at(high) + 5, y + 5, f"{rate:.0%}")) + "</g>")  # fmt: skip
    out.append(line(at(base), top, at(base), top + tall, 'stroke-width="1.5" stroke-dasharray="6 4"'))
    if mine:
        out.append(text(left + PANEL - 8, top + 18, "OPBE", 'text-anchor="end" font-weight="bold"'))
    return out


def figure(columns: list[str], rows: dict[str, list[tuple[str, str]]], tall: float) -> str:
    """The legend, a title over each column, and each row's title over its panels, a behaviour and a way each."""
    out, top, step = [], 82, tall + 44
    for n, (color, does) in enumerate(SENSES.values()):
        out += [f'<rect x="{n * 150}" y="4" width="12" height="12" fill="{color}"/>', text(n * 150 + 18, 15, does)]
    out += [line(300, 10, 326, 10, 'stroke-width="1.5" stroke-dasharray="6 4"'), text(332, 15, "No vector")]
    out += [text(left + PANEL / 2, 48, title, 'text-anchor="middle" font-weight="bold"')
            for left, title in zip(LEFTS, columns, strict=True)]  # fmt: skip
    for n, (title, panels) in enumerate(rows.items()):
        out.append(text(0, top + n * step - 8, title, 'font-style="italic"'))
        for left, (behavior, way) in zip(LEFTS, panels, strict=True):
            out += panel(left, top + n * step, tall, behavior, way)
    bottom = top + (len(rows) - 1) * step + tall
    out += [text(left + INSET + x * (PANEL - 2 * INSET), bottom + 18, f"{x:.0%}", 'text-anchor="middle"')
            for left in LEFTS for x in (0, 0.5, 1)]  # fmt: skip
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 26:g}" '
            f'font-family="Times, serif" font-size="15" fill="currentColor">\n' + "\n".join(out)
            + "\n</svg>\n")  # fmt: skip


def figures() -> dict[str, str]:
    square = {title: [("sycophancy", f"{origin}.{kind}") for kind in COLUMNS] for origin, title in ROWS.items()}
    others = {title: [(behavior, way) for behavior in OTHERS] for way, title in WAYS.items()}
    return {"two-by-two": figure(list(COLUMNS.values()), square, 92),
            "two-behaviors": figure(list(OTHERS.values()), others, 76)}  # fmt: skip


if __name__ == "__main__":
    for name, svg in figures().items():
        (Path(sys.argv[1]) / f"{name}.svg").write_text(svg)

"""What the explorer in web/ shows of an experiment: its view.json, built by the experiment's view(where) with
view() and the section functions below from what its run wrote, and held to the page's rules by problems()."""

import re
from collections.abc import Mapping, Sequence

QUESTION_WORDS, FINDINGS, FINDING_WORDS, METHOD_WORDS = 16, 4, 32, 250
TITLE_WORDS, TAKEAWAY_WORDS, READ_WORDS, SECTIONS, COLUMNS, ROWS = 12, 32, 45, 8, 8, 24
FORMATS = ("percent", "count", "number", "flag")
READ = ("table", "bars", "rollouts")
MARKDOWN = re.compile(r"\*\*|`|\]\(|^#|^\s*[-*] ", re.MULTILINE)

Cell = float | int | bool | None | tuple[float, float, float]


def view(model: str | None, question: str, findings: Sequence[str], sections: Sequence[dict]) -> dict:
    """What an experiment's view(where) returns. question is the page's title, a question of a few words; findings
    are what the run showed, a short sentence each with its numbers, read before anything else on the page."""
    return {"model": model, "question": question, "findings": list(findings), "sections": list(sections)}


def column(label: str, format: str = "number", unit: str = "", hint: str = "", digits: int | None = None) -> dict:
    """A column of a table: its label as a reader says it, how its numbers are written (percent: a share from 0 to
    1, drawn as 27% and shaded; count: a whole number; number: a measure with unit after it; flag: yes or no) and
    a hint shown on hovering it. digits are the decimals: by default none for a percent (one under 1%) and two for a
    number."""
    return {"label": label, "format": format, "unit": unit, "hint": hint, "digits": digits}


def say(value: Cell, format: str = "number", unit: str = "", digits: int | None = None) -> str:
    """A value written in a sentence as the page writes it in a figure, so that findings and takeaways read like
    their figures: say(0.27, "percent") is 27%, say((0.27, 0.17, 0.39), "percent") is 27% (17% to 39%),
    say(4.2, unit="s") is 4.20 s, say(-0.5) is −0.50."""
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


def cell(value: Cell) -> object:
    """A table's or a bar's value: a number, yes or no, nothing, or (value, low, high) with its interval."""
    return list(value) if isinstance(value, tuple) else value


def control(title: str, rows: Sequence[dict], tries: Mapping[str, str],
            reference: Mapping[str, float | None] | None = None, *, takeaway: str) -> dict:  # fmt: skip
    """The rows of evaluate.compare: what each ranking's first units did when pushed, against the controls. tries
    names each column; reference, if given, is the fluency of the model's own replies in the condition aimed at."""
    reference = reference or {}
    tried = [{"key": key, "title": t, "reference": reference.get(key)} for key, t in tries.items()]
    return {"kind": "control", "title": title, "takeaway": takeaway, "tries": tried, "rows": list(rows)}


def table(title: str, *, takeaway: str, read: str, columns: Sequence[dict], rows: Mapping[str, Sequence[Cell]]) -> dict:
    """Numbers by row and column, each column made by column(). Use it when a row holds several numbers; to compare
    one number across rows, bars() says it faster."""
    return {"kind": "table", "title": title, "takeaway": takeaway, "read": read, "columns": list(columns),
            "rows": [{"name": name, "cells": [cell(c) for c in cells]} for name, cells in rows.items()]}  # fmt: skip


def bars(title: str, *, takeaway: str, read: str, rows: Mapping[str, Cell], format: str = "percent",
         unit: str = "", digits: int | None = None) -> dict:  # fmt: skip
    """One number per row as a bar from zero, with its interval when the value is (value, low, high): a rate per
    condition, seconds per setup. format, unit and digits write the numbers as column() does."""
    return {"kind": "bars", "title": title, "takeaway": takeaway, "read": read, "format": format, "unit": unit,
            "digits": digits,
            "rows": [{"name": name, "value": cell(value)} for name, value in rows.items()]}  # fmt: skip


def rollouts(title: str, circuits: Mapping[str, str], *, takeaway: str, read: str) -> dict:
    """Every rollout of a run, token by token, as neural_circuits.record wrote it to the rollouts directory: circuits
    names each circuit it read, as the page calls it."""
    return {"kind": "rollouts", "title": title, "takeaway": takeaway, "read": read, "circuits": dict(circuits)}


def problems(shown: dict) -> list[str]:
    """What keeps a view.json from the page: a missing part, words past their limit, markdown, labels that are code
    or that start in lower case."""
    try:
        return checked(shown)
    except (KeyError, TypeError, AttributeError) as error:
        return [f"not a view of this contract: {type(error).__name__} {error}"]


def lower(text: str) -> bool:
    """Whether a text starts in lower case, as a sentence does not; a name like vLLM or bf16 does not count."""
    first = text.split()[0] if text.split() else ""
    return first.isalpha() and first.islower() or first.endswith(("'s", "’s")) and first[:-2].islower()


def label(where: str, name: object) -> list[str]:
    """A label a reader says: no underscore, and not in lower case first, as a sentence starts."""
    text = str(name)
    return [f"{where}: label {text!r}"] if "_" in text or not text.strip() or lower(text) else []


def checked(shown: dict) -> list[str]:
    out: list[str] = []

    def text(where: str, value: object, words: int, required: bool = True) -> None:
        if not isinstance(value, str) or not value.strip():
            if required:
                out.append(f"{where}: missing")
            return
        if len(value.split()) > words:
            out.append(f"{where}: {len(value.split())} words, at most {words}")
        if MARKDOWN.search(value):
            out.append(f"{where}: markdown")
        if lower(value):
            out.append(f"{where}: starts in lower case")

    text("question", shown.get("question"), QUESTION_WORDS)
    if not str(shown.get("question", "")).rstrip().endswith("?"):
        out.append("question: not a question")
    findings = shown.get("findings") or []
    if not 1 <= len(findings) <= FINDINGS:
        out.append(f"findings: {len(findings)}, from 1 to {FINDINGS}")
    for i, finding in enumerate(findings):
        text(f"findings[{i}]", finding, FINDING_WORDS)
    text("method", " ".join(shown.get("method", [])), METHOD_WORDS, False)
    sections = shown.get("sections") or []
    if not 1 <= len(sections) <= SECTIONS:
        out.append(f"sections: {len(sections)}, from 1 to {SECTIONS}")
    for i, section in enumerate(sections):
        where = f"sections[{i}] ({section.get('kind')})"
        text(f"{where}.title", section.get("title"), TITLE_WORDS)
        text(f"{where}.takeaway", section.get("takeaway"), TAKEAWAY_WORDS)
        text(f"{where}.read", section.get("read"), READ_WORDS, section.get("kind") in READ)
        if section.get("kind") == "table":
            columns, rows = section["columns"], section["rows"]
            if len(columns) > COLUMNS or len(rows) > ROWS:
                out.append(f"{where}: {len(columns)} columns and {len(rows)} rows, at most {COLUMNS} and {ROWS}")
            for c in columns:
                out += label(f"{where} column", c["label"])
                if c["format"] not in FORMATS:
                    out.append(f"{where}: column {c['label']!r} format {c['format']!r}")
            for row in rows:
                out += label(f"{where} row", row["name"])
                if len(row["cells"]) != len(columns):
                    out.append(f"{where}: row {row['name']!r} has {len(row['cells'])} cells")
        if section.get("kind") == "control":
            for name in {row["ranking"] for row in section["rows"] if row["ranking"]}:
                out += [f for part in name.split(".") for f in label(f"{where} ranking", part)]
        if section.get("kind") == "rollouts":
            for name in section["circuits"].values():
                out += label(f"{where} circuit", name)
        if section.get("kind") == "bars":
            if section["format"] not in FORMATS[:3] or not 1 <= len(section["rows"]) <= ROWS:
                out.append(f"{where}: format {section['format']!r}, {len(section['rows'])} rows")
            for row in section["rows"]:
                out += label(f"{where} row", row["name"])
    return out

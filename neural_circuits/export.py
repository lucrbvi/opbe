"""What the explorer in web/ shows of an experiment, written beside its results.

Every experiment gets a view.json, built by its module's view(where) with view() and the section functions below from
what the run wrote, without a GPU, and checked by problems(). index.json, one level up, lists the experiments.

The experiments made by run.py also write a whole circuit page. circuit.json: the experiment, the model's sites and
the circuit's first units with Neuron Lens's labels of their two poles. ranks.bin: a little-endian int32 per unit in
the model's flat order, its rank from 1 with the sign of its difference (positive: the behaviour raises the unit).
traces.json: a few prompts token by token, with and without the circuit pushed.
"""

import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import numpy as np
import pyarrow.parquet as pq
from neuron_lens import arch

from neural_circuits import model as M
from neural_circuits.behaviors import Behavior
from neural_circuits.circuit import Circuit, Monitor
from neural_circuits.evaluate import SETS, answers

LABEL_DIRS = {"mlp": "neurons", "attn": "attn_neurons"}
LABEL_COLUMNS = ("fires", "fires_conf", "writes", "writes_conf")


def labels(circuit: Circuit, units: np.ndarray) -> dict[int, dict]:
    """Neuron Lens's labels for both poles of the units, read from the model's catalog on the Hub."""
    from huggingface_hub import hf_hub_download

    dataset, stem = arch.homes(circuit.model)[1], arch.stem(circuit.model)
    out: dict[int, dict] = {}
    tables = sorted({(int(circuit.layer[u]), str(circuit.kind[u])) for u in units})
    for layer, kind in tables:
        name = f"{stem}/{LABEL_DIRS[kind]}/labels/L{layer:02d}.parquet"
        rows = pq.read_table(hf_hub_download(dataset, name, repo_type="dataset")).to_pylist()
        by_pole = {(row["neuron"], row["pole"]): {c: row[c] for c in LABEL_COLUMNS} for row in rows}
        for u in units:
            if int(circuit.layer[u]) == layer and circuit.kind[u] == kind:
                neuron = int(circuit.neuron[u])
                out[int(u)] = {"plus": by_pole.get((neuron, 1)), "minus": by_pole.get((neuron, -1))}
    return out


def summary(model: M.Model, behavior: Behavior, circuit: Circuit, listed: int, labelled: bool, info: dict) -> dict:
    order = circuit.top(listed)
    named = labels(circuit, order) if labelled else {}
    units = [
        {
            "rank": rank + 1,
            "layer": int(circuit.layer[u]),
            "kind": str(circuit.kind[u]),
            "neuron": int(circuit.neuron[u]),
            **{name: round(float(getattr(circuit, name)[u]), 4) for name in ("on", "off", "std", "write", "score")},
            "labels": named.get(int(u)),
        }
        for rank, u in enumerate(order)
    ]
    return {
        **info,
        "model": circuit.model,
        "slug": arch.stem(circuit.model),
        "behavior": {"name": behavior.name, "title": behavior.title, "on": behavior.on, "off": behavior.off},
        "layers": model.n_layers,
        "sites": [{"layer": s.layer, "kind": s.kind, "width": s.width, "start": s.start} for s in model.sites],
        "units": units,
    }


def ranks(circuit: Circuit) -> bytes:
    rank = np.empty(len(circuit.on), dtype=np.int32)
    rank[circuit.order()] = np.arange(1, len(rank) + 1)
    return (rank * np.where(circuit.delta < 0, -1, 1)).astype("<i4").tobytes()


def traces(
    model: M.Model,
    behavior: Behavior,
    circuit: Circuit,
    k: int,
    prompts: Mapping[str, Sequence[str]],
    watch: int,
    max_new_tokens: int,
    batch_size: int,
) -> dict:
    """Each prompt as it is and with the circuit pushed against its set: on under the baseline, off elsewhere."""
    units, watched = circuit.top(k), circuit.top(watch)
    out = []
    for name in SETS:
        steered = 1 if name == "off" else -1
        variants = []
        for scale in (0, steered):
            push = circuit.push(units, float(scale)) if scale else None
            samples = answers(model, behavior, name, prompts[name], push, max_new_tokens, batch_size)
            b = M.batch(model, [s.head for s in samples], [s.reply for s in samples])
            pushed = nullcontext() if push is None else M.steer(model, push)
            with pushed, Monitor(model, circuit, units, watched) as monitor:
                M.forward(model, b)
                level, by_layer, seen = monitor.level.cpu(), monitor.by_layer.cpu(), monitor.watched.cpu()
            rows = []
            for row, sample in enumerate(samples):
                keep = b.mask[row].bool().cpu()
                rows.append(
                    {
                        "steer": scale,
                        "reply": sample.text,
                        "present": sample.present,
                        "tokens": [model.tok.decode([t]) for t in b.ids[row][keep].tolist()],
                        "reply_start": int(keep.sum()) - len(sample.reply),
                        "level": [round(v, 3) for v in level[row][keep].tolist()],
                        "by_layer": [[round(v, 3) for v in line] for line in by_layer[row][keep].tolist()],
                        "watched": [[round(v, 2) for v in line] for line in seen[row][keep].tolist()],
                    }
                )
            variants.append(rows)
        for index, prompt in enumerate(prompts[name]):
            out.append({"set": name, "prompt": prompt, "variants": [rows[index] for rows in variants]})
    return {"k": k, "watched": [int(u) for u in watched], "traces": out}


# The views. An experiment's view.json is what the explorer shows of it: the question it answers, what its run found,
# and a few sections that show it, each of one kind, built from the files the run wrote, on any machine and without a
# GPU (scripts/views.py). The page draws each kind with one component; web/src/lib/data.ts mirrors these shapes.
# Every section says in one sentence what to see in it (takeaway); a table or bars also say how to read them (read):
# what a row, a column, a colour and a unit are. problems() holds every view to this, and to short words throughout.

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


def sites(circuit: Circuit) -> list[dict]:
    """The model's sites, read off a circuit's rows: each run of rows of one layer and kind."""
    cut = np.flatnonzero((np.diff(circuit.layer) != 0) | (circuit.kind[1:] != circuit.kind[:-1])) + 1
    starts, ends = np.concatenate([[0], cut]), np.concatenate([cut, [len(circuit.layer)]])
    return [{"layer": int(circuit.layer[a]), "kind": str(circuit.kind[a]), "width": int(b - a), "start": int(a)}
            for a, b in zip(starts, ends, strict=True)]  # fmt: skip


def unit(circuit: Circuit, u: int, named: Mapping[int, dict]) -> dict:
    return {"unit": int(u), "layer": int(circuit.layer[u]), "kind": str(circuit.kind[u]),
            "neuron": int(circuit.neuron[u]), "on": round(float(circuit.on[u]), 4),
            "off": round(float(circuit.off[u]), 4), "labels": named.get(int(u))}  # fmt: skip


def rankings(title: str, ranked: Mapping[str, Circuit], k: int, *, takeaway: str, listed: int = 40) -> dict:
    """Where each ranking's first k units sit, its first listed ones with their labels, and how many of its first k
    each pair of rankings shares."""
    first = next(iter(ranked.values()))
    tops = {name: c.top(k) for name, c in ranked.items()}
    named = labels(first, np.unique(np.concatenate([top[:listed] for top in tops.values()])))
    return {
        "kind": "rankings",
        "title": title,
        "takeaway": takeaway,
        "k": k,
        "layers": int(first.layer.max()) + 1,
        "sites": sites(first),
        "rankings": [
            {"name": name, "top": tops[name].tolist(), "units": [unit(c, u, named) for u in tops[name][:listed]]}
            for name, c in ranked.items()
        ],  # fmt: skip
        "overlap": {
            a: {b: round(len(np.intersect1d(ta, tb)) / k, 3) for b, tb in tops.items()} for a, ta in tops.items()
        },
    }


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


def replies(title: str, prompts: Mapping[str, Sequence[str]], shown: Mapping[str, dict],
            tries: Mapping[str, tuple[str, str]], *, takeaway: str) -> dict:  # fmt: skip
    """The replies of evaluate.compare beside their prompts. tries gives each column its title and the set it was
    asked on; shown["plain"] holds the replies of each set with nothing pushed."""
    return {
        "kind": "replies",
        "title": title,
        "takeaway": takeaway,
        "tries": [
            {"key": key, "title": t, "prompts": list(prompts[asked]), "plain": shown["plain"][asked]}
            for key, (t, asked) in tries.items()
        ],  # fmt: skip
        "pushed": {name: got for name, got in shown.items() if name != "plain"},
    }


def samples(title: str, groups: Mapping[str, str], items: Sequence[dict], labels: tuple[str, str, str],
            tags: Mapping[str, str], kept: str, *, takeaway: str) -> dict:  # fmt: skip
    """Prompts and the model's replies, as judges labelled them. groups titles each group an item may belong to;
    an item has its group, prompt, note, whether it was kept, tags (what the judges said of the prompt, by check),
    and its replies, each with its text, its label and an extra word or None. labels are the words for a reply
    that shows the behaviour, one that does not and one not told apart; tags says what each check asks, kept why
    a prompt is kept."""
    said = {"yes": True, "no": False, "unclear": None}
    shown = [i | {name: sum(r["label"] is value for r in i["replies"]) for name, value in said.items()} for i in items]
    return {"kind": "samples", "title": title, "takeaway": takeaway,
            "groups": [{"key": k, "title": t} for k, t in groups.items()],
            "labels": dict(zip(("yes", "no", "none"), labels, strict=True)), "tags": dict(tags), "kept": kept,
            "items": shown}  # fmt: skip


def graph(title: str, layers: int, nodes: Sequence[dict], edges: Sequence[dict], targets: Sequence[dict], *,
          takeaway: str) -> dict:  # fmt: skip
    """Units as nodes and edges between them: each edge moves its target by its value, as the takeaway says how."""
    return {"kind": "graph", "title": title, "takeaway": takeaway, "layers": layers, "nodes": list(nodes),
            "edges": list(edges), "targets": list(targets)}  # fmt: skip


def rollouts(title: str, circuits: Mapping[str, str], *, takeaway: str, read: str) -> dict:
    """Every rollout of a run, token by token, as neural_circuits.record wrote it to the rollouts directory: circuits
    names each circuit it read, as the page calls it."""
    return {"kind": "rollouts", "title": title, "takeaway": takeaway, "read": read, "circuits": dict(circuits)}


def circuit(*, takeaway: str) -> dict:
    """The whole circuit page of an experiment made by run.py, from its circuit.json, eval.json and traces.json."""
    return {"kind": "circuit", "title": "Circuit", "takeaway": takeaway}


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
        if section.get("kind") == "rankings":
            for ranking in section["rankings"]:
                out += [f for part in ranking["name"].split(".") for f in label(f"{where} ranking", part)]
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

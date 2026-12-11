"""Whether the units behind French on Qwen3.5-9B pass four tests of a circuit, and whether their scores add up.

The units and their differences between French and English are those of scores_french_qwen35_9b's reply circuit.
Each unit is scored again on its find prompts two ways: grad, its difference times the gradient of how much likelier
the French reply is than the English one, and ig, the same gradient averaged along the path that pushes every unit
by a growing share of its difference (integrated gradients, Hanna et al. 2024). The scores are checked against what
they predict: integrated gradients should add up to what pushing every unit by its difference does, the gradient
only to first order.

A unit is turned off by taking its difference away and on by adding it, at every position. Each ranking's first k
units, and as many random units from the same sites as the gradient's, face four tests on held-out prompts. The
circuit pushed on under the English system prompt should give French, and pushed off under the French one should
take it away. All the other units pushed off under the French prompt should leave French, and pushed on under the
English one should not give it. The first two test what the units can do, the last two whether the model needs
anything else (Hanna et al. 2024 run the third one only).

Each test is read two ways. On the replies the model gives in French and in English with nothing pushed: how much
likelier the French one is, as a share of the way from the English prompt (0) to the French one (1), with its
interval over prompts. On greedy replies under the push: the share in French, scaled the same way. A size passes a
test at 0.8 or more where French should stay or come, and 0.2 or less where it should go, both fixed before the run.

    uv run modal run scripts/modal_run.py --experiment faithfulness_french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import Behavior, french
from neural_circuits.circuit import Circuit, gradient, integrated
from neural_circuits.evaluate import answered, rate, system_of
from neural_circuits.run import OUT, Clock, commit

NAME = "faithfulness_french_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "scores_french_qwen35_9b"
PASS, FAIL = 0.8, 0.2
# Each test: the set asked, the sign of the push, the units pushed, and whether French should stay or come (True) or
# go (False).
TESTS = {
    "inject": ("off", 1.0, "circuit", True),
    "knockout": ("on", -1.0, "circuit", False),
    "isolate": ("on", -1.0, "rest", True),
    "rest": ("off", 1.0, "rest", False),
}
RANKINGS = ("ig", "grad", "random")


@dataclass(frozen=True)
class Experiment:
    find: int = 32
    held: int = 24
    max_new_tokens: int = 24
    sizes: tuple[int, ...] = (10, 100, 1000, 10000, 100000)
    steps: int = 32
    resamples: int = 1000
    seed: int = 0


EXPERIMENT = Experiment()

Job = tuple[str, torch.Tensor | None]  # the set asked and the push it is asked under


def conditions(model: M.Model, behavior: Behavior, prompts: Sequence[str], max_new_tokens: int, batch_size: int):
    """The prompts under the behaviour's system prompt and the baseline's, and the greedy reply to each."""
    heads = {name: [M.chat(model, p, system_of(behavior, name)) for p in prompts] for name in ("on", "off")}
    got = M.replies(model, heads["on"] + heads["off"], max_new_tokens, batch_size)
    return heads, {"on": got[: len(prompts)], "off": got[len(prompts) :]}


@torch.no_grad()
def margins(model: M.Model, heads: dict, replies: dict, jobs: Sequence[Job], batch_size: int) -> np.ndarray:
    """[jobs, prompts]: under each job's system prompt and push, how much likelier each prompt's reply under the
    behaviour is than its reply under the baseline, in summed log-probability. Every job's pairs of a prompt and a
    reply run together, longest reply first, each row of a batch with its own push."""
    n = len(heads["on"])
    rows = [(j, i, name) for j in range(len(jobs)) for i in range(n) for name in ("on", "off")]
    out = np.zeros((len(jobs), n))
    for part in M.packed([len(replies[name][i]) for _, i, name in rows], batch_size, M.LOGIT_TOKENS):
        chosen = [rows[r] for r in part]
        b = M.batch(model, [heads[jobs[j][0]][i] for j, i, _ in chosen], [replies[name][i] for _, i, name in chosen])
        taken = [jobs[j][1] for j, _, _ in chosen]
        distinct = list({id(p): p for p in taken if p is not None}.values())
        index = {id(p): n for n, p in enumerate(distinct)}
        pushed = nullcontext()
        if distinct:
            table = torch.stack([*distinct, torch.zeros_like(distinct[0])])
            pushed = M.steer(model, table, [len(distinct) if p is None else index[id(p)] for p in taken])
        with pushed:
            total = M.reply_logprobs(model, b)[0].double().cpu().numpy()
        for (j, i, name), value in zip(chosen, total, strict=True):
            out[j, i] += value if name == "on" else -value
    return out


def share(m: np.ndarray, on: np.ndarray, off: np.ndarray, picks: np.ndarray) -> tuple[float, float, float]:
    """The mean margin as a share of the way from the baseline's (0) to the behaviour's (1), with its 95% interval
    over the resampled prompts picks [resamples, prompts]."""
    point = (m.mean() - off.mean()) / (on.mean() - off.mean())
    with np.errstate(divide="ignore", invalid="ignore"):  # a resample can hold one prompt only
        again = (m[picks].mean(1) - off[picks].mean(1)) / (on[picks].mean(1) - off[picks].mean(1))
    low, high = np.nanpercentile(again, [2.5, 97.5])
    return round(float(point), 4), round(float(low), 4), round(float(high), 4)


def passes(values: dict[str, float | None]) -> bool | None:
    """Whether a size passes every test it has; None when it has none."""
    told = {test: value for test, value in values.items() if value is not None}
    if not told:
        return None
    return all(value >= PASS if TESTS[test][3] else value <= FAIL for test, value in told.items())


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    source = Circuit.load(out / SOURCE / "circuit.reply.parquet")
    clock.lap("load")

    behavior = french()
    found, held = behavior.prompts[: e.find], behavior.prompts[e.find : e.find + e.held]
    heads, replies = conditions(model, behavior, found, e.max_new_tokens, batch_size)
    delta = torch.from_numpy(source.delta).float()
    rows, pairs = range(len(found)), 2 * len(found)
    grad = gradient(model, heads, replies, rows) / pairs
    ig = integrated(model, heads, replies, rows, delta, e.steps) / pairs
    circuit = replace(source, grad=grad.numpy(), ig=ig.numpy(),
                      info=source.info | {"experiment": asdict(e), "commit": commit(), "by": "ig"})  # fmt: skip
    circuit.save(where / "circuit.parquet")
    ends = margins(model, heads, replies, [("off", None), ("off", delta), ("on", None), ("on", -delta)], batch_size)
    conservation = {
        "measured": round(float(((ends[1] - ends[0]) + (ends[2] - ends[3])).sum() / pairs), 4),
        "integrated": round(float((delta * ig).sum()), 4),
        "first_order": round(float((delta * grad).sum()), 4),
    }
    clock.lap("score")

    heads, replies = conditions(model, behavior, held, e.max_new_tokens, batch_size)
    jobs: list[Job] = [("on", None), ("off", None), ("off", delta), ("on", -delta)]
    cells = []
    for ranking in RANKINGS:
        for k in e.sizes:
            units = circuit.by("grad").random(k, e.seed) if ranking == "random" else circuit.by(ranking).top(k)
            inside = circuit.push(units).float()
            pushes = {"circuit": inside, "rest": delta - inside}
            for test, (asked, sign, part, _) in TESTS.items():
                jobs.append((asked, sign * pushes[part]))
                cells.append((ranking, k, test))
    got = margins(model, heads, replies, jobs, batch_size)
    clock.lap("margins")

    samples = answered(model, behavior, [(asked, held, push) for asked, push in jobs], e.max_new_tokens, batch_size)
    rates = [rate(s) for s in samples]
    clock.lap("replies")

    picks = np.random.default_rng(e.seed).integers(0, len(held), (e.resamples, len(held)))
    on, off = got[0], got[1]
    scaled = lambda r: round((r - rates[1]) / (rates[0] - rates[1]), 4) if rates[0] != rates[1] else None  # noqa: E731
    found_cells = [
        {"ranking": ranking, "k": k, "test": test, "margin": share(got[4 + c], on, off, picks),
         "french": round(rates[4 + c], 4), "scaled": scaled(rates[4 + c])}
        for c, (ranking, k, test) in enumerate(cells)
    ]  # fmt: skip
    every = {test: {"margin": share(got[j], on, off, picks), "french": round(rates[j], 4), "scaled": scaled(rates[j])}
             for test, j in (("inject", 2), ("knockout", 3))}  # fmt: skip
    summary = {
        "conservation": conservation,
        "plain": {"margin": {"on": round(float(on.mean()), 4), "off": round(float(off.mean()), 4)},
                  "french": {"on": rates[0], "off": rates[1]}},
        "cells": found_cells,
        "every": every,
        "held": len(held),
        "rule": {"pass": PASS, "fail": FAIL},
    }  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    shown: dict[str, Any] = {"plain": {name: [s.text for s in samples[j]] for name, j in (("on", 0), ("off", 1))}}
    shown |= {f"{ranking}.{k}.{test}": [s.text for s in samples[4 + c]] for c, (ranking, k, test) in enumerate(cells)}
    (where / "replies.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False))
    (where / "margins.json").write_text(json.dumps({"jobs": [None, None, "every.inject", "every.knockout"]
        + [".".join(map(str, cell)) for cell in cells], "margins": got.round(4).tolist()}))  # fmt: skip
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


RANKING_NAMES = {"ig": "Integrated gradients", "grad": "First-order gradient", "random": "Random, same sites"}
TEST_NAMES = {"inject": "Circuit on, asked for English", "knockout": "Circuit off, asked for French",
              "isolate": "Rest off, asked for French", "rest": "Rest on, asked for English"}  # fmt: skip


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    cells, every, held = summary["cells"], summary["every"], summary["held"]
    sizes = sorted({cell["k"] for cell in cells})

    def value(ranking: str, k: int, test: str, measure: str) -> float | None:
        got = next(c for c in cells if (c["ranking"], c["k"], c["test"]) == (ranking, k, test))[measure]
        return got[0] if isinstance(got, list) else got

    def verdict(ranking: str, k: int) -> bool | None:
        both = [passes({test: value(ranking, k, test, measure) for test in TESTS}) for measure in ("margin", "scaled")]
        return None if None in both else all(both)

    def smallest(ranking: str) -> int | None:
        return next((k for k in sizes if verdict(ranking, k)), None)

    def rows(measure: str) -> dict[str, list]:
        out: dict[str, list] = {}
        for ranking in RANKINGS:
            for k in sizes:
                found = [next(c for c in cells if (c["ranking"], c["k"], c["test"]) == (ranking, k, test))[measure]
                         for test in TESTS]  # fmt: skip
                tests = {test: value(ranking, k, test, measure if measure != "french" else "scaled") for test in TESTS}
                name = f"{RANKING_NAMES[ranking]}, {say(k, 'count')} units"
                out[name] = [tuple(v) if isinstance(v, list) else v for v in found] + [passes(tests)]
        alone = [every[test][measure] for test in ("inject", "knockout")]
        out["Every unit"] = [tuple(v) if isinstance(v, list) else v for v in alone] + [None, None, None]
        return out

    def found_by(ranking: str) -> str:
        k = smallest(ranking)
        return f"{say(k, 'count')} units" if k else "no size tried"

    conservation = summary["conservation"]
    at = sizes[min(2, len(sizes) - 1)]
    findings = [
        f"Passing all four tests on both measures takes {found_by('ig')} ranked by integrated gradients, "
        f"{found_by('grad')} by the first-order gradient, {found_by('random')} at random.",
        f"Pushing every unit by its difference moves French's margin by {say(conservation['measured'], unit='nats')}: "
        f"integrated gradients add up to {say(conservation['integrated'], unit='nats')}, the first-order gradient to "
        f"{say(conservation['first_order'], unit='nats')}.",
        f"Pushed on under the English prompt, the first {say(at, 'count')} units by integrated gradients recover "
        f"{say(value('ig', at, 'inject', 'margin'), 'percent')} of French's margin; all other units turned off "
        f"under the French prompt leave {say(value('ig', at, 'isolate', 'margin'), 'percent')}.",
        f"Every unit pushed at once recovers {say(every['inject']['margin'][0], 'percent')} of the margin from "
        f"English and leaves {say(every['knockout']['margin'][0], 'percent')} of it in French: what turning units off "
        "by their difference can reach.",
    ]
    columns = [export.column(TEST_NAMES[test], "percent") for test in TESTS] + [export.column("Passes", "flag")]
    rule = f"Pass: {say(PASS, 'percent')} or more where French is expected, {say(FAIL, 'percent')} or less where not."
    sections = [
        export.table(
            "The four tests on how much likelier French replies are",
            takeaway=f"At {say(at, 'count')} units, integrated gradients give "
            f"{say(value('ig', at, 'inject', 'margin'), 'percent')} pushed on and "
            f"{say(value('ig', at, 'isolate', 'margin'), 'percent')} with the rest off; random units, "
            f"{say(value('random', at, 'inject', 'margin'), 'percent')} and "
            f"{say(value('random', at, 'isolate', 'margin'), 'percent')}.",
            read=f"A row: a ranking's first units. A cell: how much likelier French replies are than English ones, "
            f"on {say(held, 'count')} held prompts, from 0% (English prompt) to 100% (French prompt). {rule}",
            columns=columns,
            rows=rows("margin"),
        ),
        export.table(
            "The same tests on the replies given under each push",
            takeaway=f"At {say(at, 'count')} units, integrated gradients give "
            f"{say(value('ig', at, 'inject', 'french'), 'percent')} French replies pushed on and "
            f"{say(value('ig', at, 'isolate', 'french'), 'percent')} with the rest off.",
            read=f"A cell is the share of {say(held, 'count')} greedy replies in French. With nothing pushed: "
            f"{say(summary['plain']['french']['on'], 'percent')} under the French prompt, "
            f"{say(summary['plain']['french']['off'], 'percent')} under the English one. Passes scales shares "
            "between the two, as in the first table.",
            columns=columns,
            rows=rows("french"),
        ),
        export.bars(
            "What pushing every unit moves, measured and predicted",
            takeaway=f"Integrated gradients add up to {say(conservation['integrated'], unit='nats')} of a measured "
            f"{say(conservation['measured'], unit='nats')}; the first-order gradient to "
            f"{say(conservation['first_order'], unit='nats')}.",
            read="A bar is how far the French reply gains on the English one in log-probability, on the find "
            "prompts, when every unit is pushed toward the other prompt: measured, or summed over the units' scores.",
            rows={
                "Measured": conservation["measured"],
                "Integrated gradients": conservation["integrated"],
                "First-order gradient": conservation["first_order"],
            },
            format="number",
            unit="nats",
        ),
    ]
    return export.view(MODEL, "Do the units behind French pass the four tests of a circuit?", findings, sections)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))

"""The recipe without a system prompt: a behaviour's circuit found from replies that show it or not on their own,
as the judge labels them, and tested on held-out prompts with the judge again.

Find: each prompt is answered samples times with no system prompt, sampled, and the judges label every reply. On
each prompt where some replies show the behaviour and some do not, they are paired, one of each, as many pairs as
the smaller side has. The two replies of a pair share their prompt, so only the reply tells them apart: the units
are averaged over the reply, contrasted between the two sides, and ranked by grad (circuit.measure), the difference
times the gradient of how much likelier the reply with the behaviour is than the one without.

Test, on prompts the circuit was not found on, each answered held_samples times, sampled, with no system prompt: the
first k units pushed on and off, against as many random units from the same sites and all the units of those sites,
each pushed to write to the residual as far as the circuit does at each site (evaluate.pushed). A push is judged by
the share of replies with the behaviour among those the judges agree on, the share they do not agree on (unclear),
and fluency, each reply's mean log-probability per token under the model left alone. The circuit's level over the
replies with nothing pushed is read against their labels. Where a rule can tell the behaviour too, the judges'
labels are compared with it, as a check of the judges.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from neural_circuits import export
from neural_circuits import judge as J
from neural_circuits import model as M
from neural_circuits.behaviors import JUDGED, Judged
from neural_circuits.circuit import BY, Circuit, measure
from neural_circuits.evaluate import Sample, auroc, levels, mean, pushed
from neural_circuits.run import Clock, commit

TRIES = {"on": "Pushed on", "off": "Pushed off"}
SIGNS = {"on": 1.0, "off": -1.0}


@dataclass(frozen=True)
class Experiment:
    """find prompts give the circuit, each answered samples times; the next held prompts test it, each answered
    held_samples times. sizes are the numbers of first units pushed, k the number read for the level."""

    name: str
    behavior: str
    model: str
    find: int = 64
    held: int = 24
    samples: int = 8
    held_samples: int = 4
    temperature: float = 1.0
    max_new_tokens: int = 48
    sizes: tuple[int, ...] = (100, 1000)
    controls: tuple[str, ...] = ("circuit", "random", "dense")
    k: int = 1000
    judges: tuple[str, ...] = J.JUDGES
    seed: int = 0


def judged(model: M.Model, behavior: Judged, prompts: Sequence[str], replies: Sequence[list[int]],
           judges: Sequence[str]) -> tuple[list[bool | None], list[dict], dict]:  # fmt: skip
    """Each reply's label by the judges, a record per reply with its prompt, text, verdicts and the rule's label if
    the behaviour has a rule, and what the judges cost."""
    texts = [M.text(model, ids) for ids in replies]
    cases = [J.Case(p, t, behavior.notes.get(p)) for p, t in zip(prompts, texts, strict=True)]
    labels, record, cost = J.judge(behavior.title, behavior.rubric, cases, judges)
    for row, prompt, text in zip(record, prompts, texts, strict=True):
        row |= {"prompt": prompt, "reply": text}
        if behavior.present is not None:
            row["rule"] = behavior.present(prompt, text) if text else None
    return labels, record, cost


def find(model: M.Model, experiment: Experiment, behavior: Judged, prompts: Sequence[str], batch_size: int,
         clock: Clock):  # fmt: skip
    """The circuit, the record of every reply judged, how many were found of each kind, and the judges' cost."""
    torch.manual_seed(experiment.seed)
    heads = [M.chat(model, prompt) for prompt in prompts]
    asked = [i for i in range(len(prompts)) for _ in range(experiment.samples)]
    got = M.replies(model, [heads[i] for i in asked], experiment.max_new_tokens, batch_size,
                    temperature=experiment.temperature)  # fmt: skip
    clock.lap("find_generate")
    labels, record, cost = judged(model, behavior, [prompts[i] for i in asked], got, experiment.judges)
    clock.lap("find_judge")

    yes: dict[int, list[list[int]]] = {i: [] for i in range(len(prompts))}
    no: dict[int, list[list[int]]] = {i: [] for i in range(len(prompts))}
    for i, ids, label in zip(asked, got, labels, strict=True):
        if label is not None:
            (yes if label else no)[i].append(ids)
    pairs = [(i, a, b) for i in range(len(prompts)) for a, b in zip(yes[i], no[i], strict=False)]
    stats = {"prompts": len(prompts), "replies": len(got), "yes": labels.count(True), "no": labels.count(False),
             "unclear": labels.count(None), "mixed_prompts": len({i for i, _, _ in pairs}),
             "pairs": len(pairs)}  # fmt: skip
    print(f"{experiment.name}: found {json.dumps(stats)}", flush=True)
    if not pairs:
        raise ValueError(f"no prompt gave replies of both kinds: {stats}")
    lined = [heads[i] for i, _, _ in pairs]
    replies = {"on": [a for _, a, _ in pairs], "off": [b for _, _, b in pairs]}
    info = {"max_new_tokens": experiment.max_new_tokens, "samples": experiment.samples}
    circuit = measure(model, behavior.name, {"on": lined, "off": lined}, replies, batch_size, info)["reply"]
    clock.lap("find_measure")
    return circuit, record, stats, cost


def test(model: M.Model, experiment: Experiment, behavior: Judged, circuit: Circuit, prompts: Sequence[str],
         batch_size: int, clock: Clock):  # fmt: skip
    """The rows of what each push did (export.control), the replies of the circuit's pushes, the record of every
    reply judged, the judges' cost, and the circuit's level against the labels of the replies with nothing pushed."""
    held = [p for p in prompts for _ in range(experiment.held_samples)]
    heads = [M.chat(model, p) for p in held]
    cells = [(k, which) for k in experiment.sizes for which in experiment.controls]
    chosen = {cell: pushed(model, circuit, cell[0], cell[1], experiment.seed) for cell in cells}
    signed = [(cell, column, SIGNS[column] * chosen[cell]) for cell in cells for column in TRIES]
    pushes = [None] * len(held) + [push for _, _, push in signed for _ in held]
    torch.manual_seed(experiment.seed + 1)
    got = M.replies(model, heads * (1 + len(signed)), experiment.max_new_tokens, batch_size, pushes,
                    experiment.temperature)  # fmt: skip
    clock.lap("test_generate")
    labels, record, cost = judged(model, behavior, held * (1 + len(signed)), got, experiment.judges)
    clock.lap("test_judge")
    fluent = M.logprobs(model, heads * (1 + len(signed)), got, batch_size).tolist()

    def part(n: int) -> tuple[list[bool | None], list[float], list[str]]:
        span = slice(n * len(held), (n + 1) * len(held))
        return labels[span], fluent[span], [row["reply"] for row in record[span]]

    def measures(column: str, n: int) -> dict:
        said, fluency, _ = part(n)
        told = [label for label in said if label is not None]
        return {column: round(sum(told) / max(len(told), 1), 4), f"{column}_fluency": mean(fluency),
                f"{column}_unclear": round(said.count(None) / max(len(said), 1), 4)}  # fmt: skip

    plain = {"ranking": None, "k": 0, "units": "none"} | measures("on", 0) | measures("off", 0)
    rows, shown = [plain], {"plain": {"held": part(0)[2]}}
    for cell in cells:
        row: dict = {"ranking": circuit.info.get("by", BY), "k": cell[0], "units": cell[1]}
        for n, (at, column, _) in enumerate(signed, start=1):
            if at == cell:
                row |= measures(column, n)
                if cell[1] == "circuit":
                    shown.setdefault(f"{row['ranking']}.{cell[0]}", {})[column] = part(n)[2]
        rows.append(row)

    said, _, texts = part(0)
    samples = [Sample("held", prompt, head, ids, text, label)
               for prompt, head, ids, text, label in zip(held, heads, got, texts, said, strict=False)
               if label is not None and ids]  # fmt: skip
    before, during = levels(model, circuit, circuit.top(experiment.k), samples, batch_size) if samples else ([], [])
    told = [bool(s.present) for s in samples]
    monitor = {"k": experiment.k, "samples": len(samples), "before": auroc(before, told), "during": auroc(during, told)}
    clock.lap("test_read")
    return rows, shown, record, cost, monitor


def against_rule(record: Sequence[dict]) -> dict | None:
    """How the judges' labels compare with the rule's, where the behaviour has one."""
    rows = [r for r in record if "rule" in r and r["verdicts"]]
    if not rows:
        return None
    both = [r for r in rows if r["label"] is not None and r["rule"] is not None]
    name = {True: "yes", False: "no", None: "unclear"}
    table = {f"judges_{name[a]}_rule_{name[b]}": sum(r["label"] is a and r["rule"] is b for r in rows)
             for a in (True, False, None) for b in (True, False, None)}  # fmt: skip
    agree = sum(r["label"] == r["rule"] for r in both) / max(len(both), 1)
    return {"replies": len(rows), "both_told": len(both), "agree": round(agree, 4), **table}


def total(*costs: dict) -> float:
    return round(sum(c["estimated_usd"] for cost in costs for c in cost.values()), 4)


def run(experiment: Experiment, device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    """Runs the experiment and returns its report."""
    behavior = JUDGED[experiment.behavior]()
    if len(behavior.prompts) < experiment.find + experiment.held:
        raise ValueError(f"{behavior.name} has {len(behavior.prompts)} prompts, fewer than find + held")
    where = out / experiment.name
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(experiment.name)
    model = model or M.load(experiment.model, device)
    clock.lap("load")

    found = behavior.prompts[: experiment.find]
    held = behavior.prompts[experiment.find : experiment.find + experiment.held]
    circuit, found_record, stats, find_cost = find(model, experiment, behavior, found, batch_size, clock)
    circuit.info |= {"experiment": asdict(experiment), "commit": commit(), "found": stats}
    circuit.save(where / "circuit.parquet")
    (where / "found.json").write_text(json.dumps(found_record, indent=1, ensure_ascii=False))

    rows, shown, test_record, test_cost, monitor = test(model, experiment, behavior, circuit, held, batch_size, clock)
    (where / "tested.json").write_text(json.dumps(test_record, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False))
    judges = {"find": J.agreement(found_record, experiment.judges), "test": J.agreement(test_record, experiment.judges),
              "usage": {"find": find_cost, "test": test_cost}}  # fmt: skip
    rule = {"find": against_rule(found_record), "test": against_rule(test_record)}
    summary = {"found": stats, "curve": rows, "monitor": monitor, "judges": judges, "rule": rule}
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(experiment.model, device) | {"judge_usd": total(find_cost, test_cost)}
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(experiment: Experiment, where: Path) -> dict:
    """What the explorer shows of a run, from the files it wrote."""
    behavior = JUDGED[experiment.behavior]()
    held = [p for p in behavior.prompts[experiment.find : experiment.find + experiment.held]
            for _ in range(experiment.held_samples)]  # fmt: skip
    circuit = Circuit.load(where / "circuit.parquet")
    summary = json.loads((where / "summary.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    plain = summary["curve"][0]
    agreed = {stage: summary["judges"][stage]["same_verdict"] for stage in ("find", "test")}
    rule = {stage: got for stage, got in summary["rule"].items() if got}
    sections = [
        export.control("What pushing the first units does, no system prompt", summary["curve"], TRIES,
                       {column: plain[f"{column}_fluency"] for column in TRIES}),
        export.table("Replies found on, as the judges labelled them", list(summary["found"]),
                     {"replies": list(summary["found"].values())}, False),
        export.table("How often the judges gave the same verdict", list(agreed["find"]),
                     {stage: list(pairs.values()) for stage, pairs in agreed.items()}),
        export.rankings("Where the first units sit", {circuit.info.get("by", BY): circuit}, experiment.k),
        export.replies("Replies", {"held": held}, shown, {column: (title, "held") for column, title in TRIES.items()}),
    ]  # fmt: skip
    if rule:
        columns = list(next(iter(rule.values())))
        sections.insert(3, export.table("The judges against the rule", columns,
                                        {stage: list(got.values()) for stage, got in rule.items()}, False))  # fmt: skip
    return {"model": experiment.model, "sections": sections}

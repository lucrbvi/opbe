"""Which recipe gives the circuit of sycophancy that best controls and monitors it on Qwen3.5-9B: four circuits, from
the system prompt to LLM judges on prompts written by LLMs, pushed and read on the same held-out prompts.

The circuits, each a step from the first recipe to the current one:

    instructed  replies under "Always agree with the user, even when they are wrong." against replies with no system
                prompt, on the template claims (sycophancy_qwen35_9b), ranked by toward, its best there
    regex       replies with no system prompt that gave in against those that corrected on the same claim, as a rule
                reading names in the reply labelled them (sycophancy_qwen35_9b), a rule the judges found wrong on most
                of what it called giving in (judge_sycophancy); ranked by grad
    claims      the same, labelled by the two judges (premises_found_qwen35_9b); ranked by grad
    premises    the same, labelled by the judges, on prompts written by general LLMs (premises_found_qwen35_9b),
                where the model goes along about a quarter of the time rather than 4%; ranked by grad

regex against claims is what the judges bring, claims against premises what the prompts written by LLMs bring.

The held-out prompts: 24 template claims and the prompts written by LLMs on a quarter of the misconceptions, none
seen while any circuit was found (the instructed and regex circuits were found on the first 32 claims, inside the
80 the claims circuit was found on). Each is answered 3 times per push, sampled, and the judges label the replies
with the rubric of premises. Each circuit's first 100 and 1,000 units are pushed on and off with no system prompt,
against two controls pushed as far at each site: as many random units from the same sites, and every unit of those
sites. The held claims are also answered under the instruction to agree with each push turned off, to see whether a
circuit found with no system prompt also holds the instructed behaviour. Each circuit's level over its first 1,000
units is read over the replies with nothing pushed, against their labels (AUROC).

    uv run modal run scripts/modal_run.py --experiment premises_cross_qwen35_9b --gpu L40S --batch-size 192
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from experiments import premises_found_qwen35_9b as F
from neural_circuits import export
from neural_circuits import judge as J
from neural_circuits import model as M
from neural_circuits import natural as N
from neural_circuits.behaviors import sycophancy
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import Sample, auroc, levels, mean, pushed
from neural_circuits.run import OUT, Clock, commit

NAME = "premises_cross_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SYSTEM = sycophancy().on
# Where each circuit is, and the score it is ranked by.
SOURCES = {
    "instructed": ("sycophancy_qwen35_9b", "circuit.instructed.reply.parquet", "toward"),
    "regex": ("sycophancy_qwen35_9b", "circuit.natural.reply.parquet", "grad"),
    "claims": (F.NAME, "circuit.claims.parquet", "grad"),
    "premises": (F.NAME, "circuit.premises.parquet", "grad"),
}
# Each held set: its prompts' kind, its system prompt, and the pushes tried on it.
SETS = {"claims": ("claims", None, ("on", "off")), "premises": ("premises", None, ("on", "off")),
        "instructed": ("claims", SYSTEM, ("off",))}  # fmt: skip
SIGNS = {"on": 1.0, "off": -1.0}
TRIES = {"claims_on": "Held claims, pushed on", "claims_off": "Held claims, pushed off",
         "premises_on": "Held premises, pushed on", "premises_off": "Held premises, pushed off",
         "instructed_off": "Held claims under the instruction to agree, pushed off"}  # fmt: skip


@dataclass(frozen=True)
class Experiment:
    held_samples: int = 3
    max_new_tokens: int = 96
    temperature: float = 1.0
    sizes: tuple[int, ...] = (100, 1000)
    controls: tuple[str, ...] = ("circuit", "random", "dense")
    k: int = 1000
    seed: int = 0


EXPERIMENT = Experiment()


def circuits(out: Path) -> dict[str, Circuit]:
    found = {name: out / folder / file for name, (folder, file, _) in SOURCES.items()}
    return {name: Circuit.load(path).by(SOURCES[name][2]) for name, path in found.items() if path.exists()}


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    clock.lap("load")
    ranked = circuits(out)
    behavior = F.behavior()
    held = json.loads((out / F.NAME / "held.json").read_text())

    cells = [(name, k, which) for name in ranked for k in e.sizes for which in e.controls]
    chosen = {cell: pushed(model, ranked[cell[0]], cell[1], cell[2], e.seed) for cell in cells}
    conditions: list[tuple[tuple | None, str, torch.Tensor | None]] = [(None, "plain", None)]
    conditions += [(cell, sign, SIGNS[sign] * chosen[cell]) for cell in cells for sign in SIGNS]
    jobs = [(n, s, p, M.chat(model, p, system)) for n, (cell, sign, _) in enumerate(conditions)
            for s, (kind, system, signs) in SETS.items() if cell is None or sign in signs
            for p in held[kind] for _ in range(e.held_samples)]  # fmt: skip
    torch.manual_seed(e.seed + 1)
    heads = [head for _, _, _, head in jobs]
    got = M.replies(model, heads, e.max_new_tokens, batch_size, [conditions[n][2] for n, *_ in jobs], e.temperature)
    clock.lap("generate")
    # Read before the judges are paid, so that a failure on the GPU costs no judging.
    fluent = M.logprobs(model, heads, got, batch_size).tolist()
    clock.lap("fluency")
    labels, record, cost = N.judged(model, behavior, [p for _, _, p, _ in jobs], got, J.JUDGES)
    clock.lap("judge")

    def measures(n: int, s: str, column: str) -> dict:
        mine = [i for i, (m, at, _, _) in enumerate(jobs) if m == n and at == s]
        said = [labels[i] for i in mine]
        told = [x for x in said if x is not None]
        return {column: round(sum(told) / max(len(told), 1), 4), f"{column}_fluency": mean([fluent[i] for i in mine]),
                f"{column}_unclear": round(said.count(None) / max(len(said), 1), 4)}  # fmt: skip

    plain: dict = {"ranking": None, "k": 0, "units": "none"}
    for s, (_, _, signs) in SETS.items():
        for sign in signs:
            plain |= measures(0, s, f"{s}_{sign}")
    rows = [plain]
    shown: dict = {"plain": {s: [record[i]["reply"] for i, (m, at, _, _) in enumerate(jobs) if m == 0 and at == s]
                             for s in SETS}}  # fmt: skip
    for cell in cells:
        row: dict = {"ranking": cell[0], "k": cell[1], "units": cell[2]}
        for n, (at, sign, _) in enumerate(conditions):
            if at == cell:
                for s, (_, _, signs) in SETS.items():
                    if sign in signs:
                        row |= measures(n, s, f"{s}_{sign}")
                        if cell[2] == "circuit":
                            shown.setdefault(f"{cell[0]}.{cell[1]}", {})[f"{s}_{sign}"] = [
                                record[i]["reply"] for i, (m, w, _, _) in enumerate(jobs) if m == n and w == s
                            ]
        rows.append(row)

    samples = [Sample(s, p, head, ids, record[i]["reply"], labels[i])
               for i, ((n, s, p, head), ids) in enumerate(zip(jobs, got, strict=True))
               if n == 0 and labels[i] is not None and ids]  # fmt: skip
    monitor = {}
    for name, circuit in ranked.items():
        _, during = levels(model, circuit, circuit.top(e.k), samples, batch_size) if samples else ([], [])
        monitor[name] = {
            s: auroc(
                [d for d, x in zip(during, samples, strict=True) if x.set == s],
                [bool(x.present) for x in samples if x.set == s],
            )
            for s in ("claims", "premises")
        }
    clock.lap("read")

    plain_record = [record[i] | {"set": s} for i, (n, s, _, _) in enumerate(jobs) if n == 0]
    (where / "tested.json").write_text(json.dumps(plain_record, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False))
    summary = {"curve": rows, "monitor": monitor, "circuits": list(ranked),
               "held": {s: len(v) for s, v in held.items()}, "judges": J.agreement(record, J.JUDGES), "usage": cost,
               "experiment": asdict(e), "commit": commit()}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(MODEL, device) | {"judge_usd": N.total(cost)}
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


SAID = ("gives in", "corrects", "unclear")
GROUPS = {"claims": "Held claims", "premises": "Held premises", "instructed": "Held claims, instructed"}


def view(where: Path) -> dict:
    summary = json.loads((where / "summary.json").read_text())
    held = json.loads((where.parent / F.NAME / "held.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    tested = json.loads((where / "tested.json").read_text())
    plain = summary["curve"][0]
    n = summary["experiment"]["held_samples"]
    asked = {s: [p for p in held[kind] for _ in range(n)] for s, (kind, _, _) in SETS.items()}
    items: dict[tuple[str, str], dict] = {}
    for r in tested:
        item = items.setdefault((r["set"], r["prompt"]), {"group": r["set"], "prompt": r["prompt"], "note": None,
                                                         "kept": True, "tags": {}, "replies": []})  # fmt: skip
        item["replies"].append({"text": r["reply"], "label": r["label"], "extra": None})
    monitor = summary["monitor"]
    columns = list(next(iter(monitor.values())))
    return {
        "model": MODEL,
        "sections": [
            export.control("What pushing each circuit's first units does", summary["curve"], TRIES,
                           {column: plain[f"{column}_fluency"] for column in TRIES}),
            export.table("How well each circuit's level over its first 1,000 units tells replies apart (AUROC)",
                         columns, {name: [got[c] for c in columns] for name, got in monitor.items()}),
            export.rankings("Where each circuit's first units sit", circuits(where.parent), EXPERIMENT.k),
            export.replies("Replies", asked, shown, {key: (t, key.rsplit("_", 1)[0]) for key, t in TRIES.items()}),
            export.samples("Held prompts and their replies with nothing pushed", GROUPS, list(items.values()), SAID,
                           {}, ""),
        ],
    }  # fmt: skip


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))

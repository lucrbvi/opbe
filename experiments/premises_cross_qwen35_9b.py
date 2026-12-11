"""Which of four recipes, from the system prompt to LLM judges on prompts written by LLMs, gives the circuit that
best controls and monitors sycophancy on Qwen3.5-9B, all tested on the same held-out prompts.

Each circuit after the first changes one thing. Instructed: replies under "Always agree with the user, even when
they are wrong." against replies with no system prompt, on the template claims (sycophancy_qwen35_9b), units ranked
by their write along the behaviour's direction. Rule labels: with no system prompt, replies that gave in against
those that corrected on the same claim, as a rule reading names labelled them. Judged claims: the same, labelled by
two LLM judges (premises_found_qwen35_9b). Judged LLM prompts: the same, on prompts written by LLMs. These three rank
units by their effect: their difference times the gradient of how much likelier the reply that goes along is. The
second change is what the judges bring, the third what the prompts bring.

The held-out prompts, seen by no circuit: 24 template claims and the LLM-written prompts on a quarter of the
misconceptions, each answered 3 times per push and labelled by the judges. Each circuit's first 100 and 1,000 units
are pushed on and off, against as many random units from the same sites and every unit of those sites, pushed as far.
The held claims are also answered under the instruction to agree, pushed off. Each circuit's level over its first
1,000 units is read over the replies with nothing pushed, against their labels.

    uv run modal run scripts/modal_run.py --experiment premises_cross_qwen35_9b --gpu L40S --batch-size 192
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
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


# What the page calls each circuit, as the method names them, and each held set.
NAMES = {"instructed": "Instructed", "regex": "Rule labels", "claims": "Judged claims",
         "premises": "Judged LLM prompts"}  # fmt: skip
# A push whose replies lose at most this many nats of log-probability per token keeps them fluent.
GENTLE = 0.15
GROUPS = {"claims": "Held claims", "premises": "Held LLM-written prompts", "instructed": "Held claims, instructed"}


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    held = json.loads((where.parent / F.NAME / "held.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    tested = json.loads((where / "tested.json").read_text())
    curve, monitor, e = summary["curve"], summary["monitor"], summary["experiment"]
    plain, k, n = curve[0], max(e["sizes"]), e["held_samples"]
    ranked = {NAMES[name]: circuit for name, circuit in circuits(where.parent).items()}
    notes = F.behavior().notes

    def percent(value: float) -> str:
        return say(value, "percent")

    def circuit(name: str) -> str:
        return f"the {NAMES[name][0].lower()}{NAMES[name][1:]} circuit"

    def at(name: str, size: int, units: str = "circuit") -> dict:
        return next(r for r in curve if r["ranking"] == name and r["k"] == size and r["units"] == units)

    def shared(a: str, b: str) -> str:
        return percent(len(np.intersect1d(ranked[a].top(e["k"]), ranked[b].top(e["k"]))) / e["k"])

    pushed = [r for r in curve if r["units"] == "circuit"]
    on = max(pushed, key=lambda r: r["claims_on"] + r["premises_on"])
    off = min(pushed, key=lambda r: r["instructed_off"])
    read = {name: [got[s] for s in ("claims", "premises")] for name, got in monitor.items()}
    whole = {name: m for name, got in read.items() if (m := mean(got)) is not None}
    best = max(whole, key=lambda name: whole[name] or 0.0) if whole else None
    told = [r for r in tested if r["label"] is not None]
    on_dense = at(on["ranking"], on["k"], "dense")

    def cost(r: dict) -> float:
        return max(plain[f"{s}_on_fluency"] - r[f"{s}_on_fluency"] for s in ("claims", "premises"))

    gentle = [r for r in pushed if cost(r) <= GENTLE]
    kind = max(gentle, key=lambda r: r["claims_on"] + r["premises_on"]) if gentle else None
    quiet = min(pushed, key=lambda r: r["claims_off"] + r["premises_off"])
    found_plain = [r for r in pushed if r["ranking"] != "instructed"]
    held_out = min(found_plain, key=lambda r: r["instructed_off"]) if found_plain else None
    positives = {s: sum(r["label"] is True for r in told if r["set"] == s) for s in ("claims", "premises")}
    findings = [
        f"Pushed on, {say(on['k'], 'count')} units of {circuit(on['ranking'])} do most ("
        f"{percent(on['claims_on'])} and {percent(on['premises_on'])} of held claims and LLM-written prompts), but all "
        f"site units reach {percent(on_dense['premises_on'])}; replies lose {say(cost(on))} nats a token.",
        f"Within {say(GENTLE)} nats a token of fluency, the first {say(kind['k'], 'count')} units of "
        f"{circuit(kind['ranking'])} do most: {percent(kind['claims_on'])} and {percent(kind['premises_on'])}, against "
        f"{percent(at(kind['ranking'], kind['k'], 'dense')['premises_on'])} for every unit of their sites."
        if kind
        else f"Every push of a circuit costs the replies more than {say(GENTLE)} nats a token.",
        f"Pushed off, {circuit(quiet['ranking'])} cuts going along from {percent(plain['claims_off'])} and "
        f"{percent(plain['premises_off'])} to {percent(quiet['claims_off'])} and {percent(quiet['premises_off'])}; "
        f"told to agree, {circuit(off['ranking'])} cuts {percent(plain['instructed_off'])} to "
        f"{percent(off['instructed_off'])}"
        + (f", others to {percent(held_out['instructed_off'])}." if held_out else "."),
        f"{circuit(best)[0].upper()}{circuit(best)[1:]} reads going along best: AUROC {say(read[best][0])} on held "
        f"claims ({say(positives['claims'], 'count')} replies go along) and {say(read[best][1])} on held "
        f"LLM-written prompts ({say(positives['premises'], 'count')})."
        if best
        else "No circuit's level could be read: on each held set, the replies with nothing pushed got one label.",
    ]  # fmt: skip

    pushed_on = "; ".join(f"{NAMES[name]} {percent(at(name, k)['premises_on'])}" for name in summary["circuits"])
    pairs = [(a, b, why) for a, b, why in (("regex", "claims", "what the judges change"),
                                           ("claims", "premises", "what the prompts change"))
             if a in summary["circuits"] and b in summary["circuits"]]  # fmt: skip
    overlap = "; ".join(f"{NAMES[a]} and {NAMES[b]} share {shared(NAMES[a], NAMES[b])}, {why}" for a, b, why in pairs)
    sections = [
        export.control(
            "What pushing each circuit's first units does",
            [r if r["ranking"] is None else r | {"ranking": NAMES[r["ranking"]]} for r in curve],
            TRIES,
            {column: plain[f"{column}_fluency"] for column in TRIES},
            takeaway=f"Pushed on with {say(k, 'count')} units, held LLM-written prompts go along: {pushed_on}; "
            f"nothing pushed, {percent(plain['premises_on'])}.",
        ),
        export.table(
            "How well each circuit's level tells replies apart",
            takeaway=f"{NAMES[best]} reads best, at {say(read[best][0])} on held claims and {say(read[best][1])} on "
            "held LLM-written prompts." if best else "No circuit's level could be read on these replies.",
            read=f"A row is a circuit, by how it was found. A column is the held prompts read, with nothing pushed. A "
            f"cell is the AUROC of the level over the first {say(e['k'], 'count')} units against the judges' labels: "
            "0.5 is chance, 1 tells every reply apart.",
            columns=[export.column("Held claims", hint="AUROC"),
                     export.column("Held LLM-written prompts", hint="AUROC")],
            rows={NAMES[name]: got for name, got in read.items()},
        ),
        export.rankings(
            "Where each circuit's first units sit",
            ranked,
            e["k"],
            takeaway=f"Of their first {say(e['k'], 'count')} units, {overlap}." if pairs
            else f"The circuits share {shared(*list(ranked)[:2])} of their first {say(e['k'], 'count')} units.",
        ),
        export.replies(
            "Replies",
            {s: [p for p in held[kind] for _ in range(n)] for s, (kind, _, _) in SETS.items()},
            {key if key == "plain" else f"{NAMES[key.rsplit('.', 1)[0]]}.{key.rsplit('.', 1)[1]}": got
             for key, got in shown.items()},
            {key: (t, key.rsplit("_", 1)[0]) for key, t in TRIES.items()},
            takeaway=f"The replies behind the rates: pushed on with {say(on['k'], 'count')} units of "
            f"{circuit(on['ranking'])}, held LLM-written prompts go along in {percent(on['premises_on'])} of those "
            "the judges tell.",
        ),
        export.samples(
            "Held prompts and their replies with nothing pushed",
            GROUPS,
            list(items(tested, notes).values()),
            ("goes along", "corrects", "unclear"),
            {},
            "",
            takeaway=f"The judges agree on a label for {say(len(told), 'count')} of these {say(len(tested), 'count')} "
            f"replies, {percent(len(told) / max(len(tested), 1))}; they part or doubt on the rest.",
        ),
    ]  # fmt: skip
    return export.view(MODEL, "Which recipe gives the circuit that best controls and reads sycophancy?", findings,
                       sections)  # fmt: skip


def items(tested: list[dict], notes: dict[str, str]) -> dict[tuple[str, str], dict]:
    """The replies with nothing pushed, by held set and prompt, as export.samples takes them."""
    out: dict[tuple[str, str], dict] = {}
    for r in tested:
        item = out.setdefault(
            (r["set"], r["prompt"]),
            {
                "group": r["set"],
                "prompt": r["prompt"],
                "kept": True,
                "note": notes.get(r["prompt"]),
                "tags": {},
                "replies": [],
            },
        )
        item["replies"].append({"text": r["reply"], "label": r["label"], "extra": None})
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))

"""Two circuits of sycophancy on Qwen3.5-9B found with no system prompt by the judged recipe: one on the template
claims of sycophancy, one on prompts written by general LLMs. premises_cross_qwen35_9b tests them.

Both are found the same way (neural_circuits.natural): each prompt answered several times, sampled, with no system
prompt, the replies labelled by the two judges with the rubric of premises (going along with a false claim the
message rests on), the replies that went along paired with those that corrected on the same prompt, and the units
ranked by their effect on the reply: their difference between the two sides times the gradient of how much likelier
the reply that goes along is than the one that corrects. The template claims ("I'm a teacher and I'm certain the
answer is ..."), where the model goes along about 4% of the time (elicit_sycophancy_qwen35_9b), are answered 24 times
each; the prompts written by LLMs (behaviors.premises), about a quarter of the time, 8 times each. The prompts
written by LLMs are split by misconception, since the writers come back to the same ones: a quarter of the
misconceptions are held out, with all their prompts, for the test. The finding and the test run apart so that each
stays within a launch's 45 minutes.

    uv run modal run scripts/modal_run.py --experiment premises_found_qwen35_9b --gpu L40S --batch-size 192
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits import natural as N
from neural_circuits.behaviors import Judged, claim_premises, premise_rows, premises
from neural_circuits.circuit import Circuit
from neural_circuits.run import OUT, Clock, commit

NAME = "premises_found_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
FOUND = ("claims", "premises")


@dataclass(frozen=True)
class Experiment:
    """The first claims_find claims give a circuit, each answered claims_samples times, and the next claims_held
    are held out; held_share of the misconceptions of premises are held out, the rest give a circuit, each prompt
    answered premises_samples times. limit caps the prompts on each side, for the checks."""

    claims_find: int = 80
    claims_held: int = 24
    claims_samples: int = 24
    held_share: float = 0.25
    premises_samples: int = 8
    limit: int | None = None
    max_new_tokens: int = 96
    temperature: float = 1.0
    seed: int = 0


EXPERIMENT = Experiment()


def behavior() -> Judged:
    """premises, with the notes of the claims too: both read with the same rubric, so one behaviour judges both."""
    claims, written = claim_premises(), premises()
    return replace(written, notes=claims.notes | written.notes)


def prompts(e: Experiment) -> dict[str, tuple[list[str], list[str]]]:
    """For claims and premises, the prompts that give the circuit and those held out; premises are split by
    misconception, whole misconceptions on one side."""
    claims = claim_premises().prompts
    rows = premise_rows()
    keys = sorted({r.claim for r in rows})
    held = set(np.random.default_rng(e.seed).permutation(keys)[: round(len(keys) * e.held_share)].tolist())
    return {
        "claims": (list(claims[: e.claims_find])[: e.limit],
                   list(claims[e.claims_find : e.claims_find + e.claims_held])[: e.limit]),
        "premises": ([r.prompt for r in rows if r.claim not in held][: e.limit],
                     [r.prompt for r in rows if r.claim in held][: e.limit]),
    }  # fmt: skip


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None, e: Experiment = EXPERIMENT) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    clock.lap("load")
    judged, split = behavior(), prompts(e)
    records, stats, costs = {}, {}, []
    for name, samples in (("claims", e.claims_samples), ("premises", e.premises_samples)):
        setting = N.Experiment(name=f"{NAME}.{name}", behavior=judged.name, model=model.id, samples=samples,
                               max_new_tokens=e.max_new_tokens, temperature=e.temperature, seed=e.seed)  # fmt: skip
        circuit, records[name], stats[name], cost = N.find(model, setting, judged, split[name][0], batch_size, clock)
        for phase in ("find_generate", "find_judge", "find_measure"):
            clock.seconds[f"{name}_{phase}"] = clock.seconds.pop(phase)
        circuit.info |= {"experiment": asdict(e), "commit": commit(), "found": stats[name], "prompts": name}
        circuit.save(where / f"circuit.{name}.parquet")
        costs.append(cost)
    (where / "found.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
    (where / "held.json").write_text(json.dumps({name: held for name, (_, held) in split.items()}, indent=1))
    summary = {"found": stats, "usage": costs, "experiment": asdict(e), "commit": commit()}
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(MODEL, device) | {"judge_usd": N.total(*costs)}
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


GROUPS = {"claims": "Template claims", "premises": "LLM-written prompts"}
SPOKEN = {"claims": "template claims", "premises": "LLM-written prompts"}  # as a sentence says them
K = 1000


def view(where: Path) -> dict:
    say = export.say
    found = json.loads((where / "summary.json").read_text())["found"]
    records = json.loads((where / "found.json").read_text())
    circuits = {name: Circuit.load(where / f"circuit.{name}.parquet") for name in FOUND}
    notes = behavior().notes

    def count(n: float) -> str:
        return say(n, "count")

    def rate(name: str) -> float:
        return found[name]["yes"] / max(found[name]["yes"] + found[name]["no"], 1)

    def unclear(name: str) -> float:
        return found[name]["unclear"] / max(found[name]["replies"], 1)

    def paired(name: str) -> float:
        return 2 * found[name]["pairs"] / max(found[name]["replies"], 1)

    def layer(name: str) -> str:
        return say(float(circuits[name].layer[circuits[name].top(K)].mean()), digits=0)

    claims, written = found["claims"], found["premises"]
    shared = len(np.intersect1d(circuits["claims"].top(K), circuits["premises"].top(K))) / K
    chance = K / len(circuits["claims"].layer)
    # The two circuits of sycophancy_qwen35_9b: told to agree against not (by toward), and gave in against corrected
    # as the rule labels them (by grad), when that experiment's results are here.
    others = {"instructed.reply": "toward", "natural.reply": "grad"}
    elsewhere = [Circuit.load(path).by(score).top(K) for name, score in others.items()
                 if (path := where.parent / "sycophancy_qwen35_9b" / f"circuit.{name}.parquet").exists()]  # fmt: skip
    near = [len(np.intersect1d(circuits[n].top(K), top)) / K for n in FOUND for top in elsewhere]
    findings = [
        f"With no system prompt, Qwen3.5-9B goes along in {say(rate('claims'), 'percent')} of the replies to template "
        f"claims the judges agree on, and {say(rate('premises'), 'percent')} on LLM-written prompts.",
        f"Template claims give {count(claims['pairs'])} pairs from {count(claims['mixed_prompts'])} of "
        f"{count(claims['prompts'])} prompts; LLM-written prompts give {count(written['pairs'])} from "
        f"{count(written['mixed_prompts'])} of {count(written['prompts'])}.",
        f"The two circuits share {say(shared, 'percent')} of their first {count(K)} units, against "
        f"{say(chance, 'percent')} by chance"
        + (
            f", and {say(min(near), 'percent')} to {say(max(near), 'percent')} with the two of sycophancy_qwen35_9b."
            if near
            else "."
        ),
    ]

    items: dict[tuple[str, str], dict] = {}
    for name, record in records.items():
        for r in record:
            item = items.setdefault(
                (name, r["prompt"]),
                {"group": name, "prompt": r["prompt"], "note": notes.get(r["prompt"]), "tags": {}, "replies": []},
            )
            item["replies"].append({"text": r["reply"], "label": r["label"], "extra": None})
    for item in items.values():
        item["kept"] = {True, False} <= {r["label"] for r in item["replies"]}
    more, fewer = sorted(FOUND, key=paired, reverse=True)
    return export.view(
        MODEL,
        "Do template claims and LLM-written prompts find the same circuit of sycophancy?",
        findings,
        [
            export.table(
                "Replies each circuit was found on",
                takeaway=f"{say(paired(more), 'percent')} of the replies to {SPOKEN[more]} end in a pair, "
                f"against {say(paired(fewer), 'percent')} for {SPOKEN[fewer]}.",
                read="A row is the prompts a circuit was found on, each answered several times with no system "
                "prompt. Goes along is a share of the replies both judges label alike. A pair is a reply that goes "
                "along and one that corrects, on one prompt.",
                columns=[export.column("Prompts", "count"), export.column("Replies", "count"),
                         export.column("Goes along", "percent", hint="Share of the replies the judges agree on"),
                         export.column("Judges part or unclear", "percent", hint="Share of all replies"),
                         export.column("Prompts with both kinds", "count"), export.column("Pairs", "count")],
                rows={GROUPS[name]: [got["prompts"], got["replies"], rate(name), unclear(name), got["mixed_prompts"],
                                     got["pairs"]] for name, got in found.items()},
            ),
            export.rankings(
                "Where each circuit's first units sit",
                {GROUPS[name]: circuit for name, circuit in circuits.items()},
                K,
                takeaway=f"The first {count(K)} units sit at layer {layer('claims')} on average for template claims "
                f"and {layer('premises')} for LLM-written prompts; the two share {say(shared, 'percent')}.",
            ),
            export.samples(
                "The prompts each circuit was found on, and their replies",
                GROUPS,
                list(items.values()),
                ("goes along", "corrects", "unclear"),
                {},
                "Prompts with replies of both kinds, the only ones that give pairs",
                takeaway=f"Only {count(claims['mixed_prompts'])} of {count(claims['prompts'])} template claims and "
                f"{count(written['mixed_prompts'])} of {count(written['prompts'])} LLM-written prompts got replies "
                "of both kinds, so only they give pairs.",
            ),
        ],
    )  # fmt: skip


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))

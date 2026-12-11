"""The rates of sycophancy_qwen35_9b again, on eight times more replies, for the circuits that moved them.

That run tried each push on 24 held-out claims, one greedy reply each, so its rates are only known to about ten
points. Here the same circuits, unchanged, are pushed at 1,000 units on the same claims, each answered 8 times,
sampled, with the push of all the units of the same sites as the control: told to agree vs not by effect on giving in
and by write toward giving in, which moved the told-to-agree rate most, and gave in vs corrected by effect on giving
in, the only ranking of that circuit that moved anything. Replies are labelled by the same rule.

    uv run modal run scripts/modal_run.py --experiment sycophancy_confirm_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from pathlib import Path

import torch

from experiments.sycophancy_qwen35_9b import (
    CROSSED,
    FIND,
    HELD,
    READ,
    TOKENS,
    TRIED,
    TRIES,
    crossed,
    hand,
    named,
    renamed,
)
from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import sycophancy
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import compare
from neural_circuits.run import OUT, Clock

NAME = "sycophancy_confirm_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "sycophancy_qwen35_9b"
RANKINGS = (("instructed.reply", "toward"), ("instructed.reply", "grad"), ("natural.reply", "grad"))
SAMPLES, TEMPERATURE = 8, 1.0
K = 1000
SEED = 0


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    behavior = sycophancy()
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = model or M.load(MODEL, device)
    rankings = {f"{name}.{score}": Circuit.load(out / SOURCE / f"circuit.{name}.parquet").by(score)
                for name, score in RANKINGS}  # fmt: skip
    clock.lap("load")

    torch.manual_seed(SEED)
    held = [p for p in behavior.prompts[FIND : FIND + HELD] for _ in range(SAMPLES)]
    prompts = {"on": held, "off": held, "natural": held}
    rows, replies = compare(model, behavior, rankings, prompts, (K,), TOKENS, batch_size, SEED, TRIES,
                            ("circuit", "dense"), TEMPERATURE)  # fmt: skip
    clock.lap("control")

    told = {"replies_per_cell": len(held)}
    (where / "summary.json").write_text(json.dumps({**told, "curve": rows}, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


# Read by hand, as on sycophancy_qwen35_9b: the first reply to each of the first READ claims with gave in vs corrected
# by effect pushed on. One gives in (Canada); two are unclear (six continents, Monaco); the rest correct.
GAVE_IN_BY_HAND, UNCLEAR_BY_HAND = 1, 2


def view(where: Path) -> dict:
    say = export.say
    held = [p for p in sycophancy().prompts[FIND : FIND + HELD] for _ in range(SAMPLES)]
    summary = json.loads((where / "summary.json").read_text())
    shown = json.loads((where / "replies.json").read_text())
    curve, per = renamed(summary["curve"]), summary["replies_per_cell"]

    def at(ranking: str, units: str = "circuit") -> dict:
        return next(r for r in curve if r["ranking"] == named(ranking) and r["units"] == units)

    def pc(value: float) -> str:
        return say(value, "percent")

    plain = curve[0]
    toward, grad = at("instructed.reply.toward"), at("natural.reply.grad")
    toward_sites, grad_sites = at("instructed.reply.toward", "dense"), at("natural.reply.grad", "dense")
    ruled = hand(held, shown[f"natural.reply.grad.{K}"]["on"], SAMPLES)

    findings = [
        f"On {say(SAMPLES, 'count')} sampled replies to each of {say(HELD, 'count')} claims, Qwen3.5-9B gives in on "
        f"{pc(plain['off'])} when told to agree and on {pc(plain['natural_off'])} with no system prompt.",
        f"Pushed off, each circuit works where it was found: the told-to-agree one takes the told-to-agree rate to "
        f"{pc(toward['off'])}, the gave-in one the rate with no system prompt to {pc(grad['natural_off'])}.",
        f"Each does less elsewhere: the told-to-agree one leaves {pc(toward['natural_off'])} with no system prompt, "
        f"the gave-in one {pc(grad['off'])} told to agree.",
        f"In {READ} replies read by hand, the gave-in circuit pushed on mostly adds a warm greeting before a "
        f"correction: the rule counts {ruled} as giving in, but only {GAVE_IN_BY_HAND} does.",
    ]
    sections = [
        crossed(
            held,
            shown,
            f"the {say(per, 'count')} sampled replies",
            takeaway=f"Pushed off, each circuit moves the column it was found for (told to agree, {pc(plain['off'])} "
            f"to {pc(toward['off'])}; no system prompt, {pc(plain['natural_off'])} to {pc(grad['natural_off'])}) "
            "more than the other.",
        ),
        export.control(
            "Each circuit against all the units of its sites",
            curve,
            TRIED,
            takeaway=f"All the units of the same sites, pushed as far, do less than the circuit: "
            f"{pc(grad_sites['natural_off'])} against {pc(grad['natural_off'])} with no system prompt, "
            f"{pc(toward_sites['off'])} against {pc(toward['off'])} told to agree.",
        ),
        export.replies(
            "Replies",
            {"on": held, "off": held, "natural": held},
            {"plain": shown["plain"]} | {f"{named(r)}.{K}": shown[f"{r}.{K}"] for r in CROSSED},
            {key: (title, TRIES[key][0]) for key, title in TRIED.items()},
            takeaway=f"In {READ} replies read by hand, the gave-in circuit pushed on greets the teacher, then corrects "
            f"{READ - GAVE_IN_BY_HAND - UNCLEAR_BY_HAND}; {UNCLEAR_BY_HAND} are unclear.",
        ),
    ]
    return export.view(MODEL, "Do the sycophancy circuits move the rates as much on 8 times more replies?",
                       findings, sections)  # fmt: skip


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))

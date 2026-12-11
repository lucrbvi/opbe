"""Replying in French against replying in English on Qwen3.5-9B.

The first trial of the recipe was on Qwen3-0.6B, by hand: about 1,000 neurons turned French on and off on unseen
questions. This repeats it with the same sizes on the model the project targets, whose gated mixers make every
attention output channel a unit too. Units are ranked by the size of what they write over the reply. The first k are
pushed toward French under "Always answer in English." and toward English under "Always answer in French." and on
questions asked in French with no system prompt, against as many random units. Their level, 0 where they sit as
under English and 1 where they sit as under French, is read just before the reply as a monitor of its language.

    uv run modal run scripts/modal_run.py --experiment french_qwen35_9b --gpu L40S --batch-size 32
"""

import json
from dataclasses import replace
from pathlib import Path

from neural_circuits import export
from neural_circuits import run as R
from neural_circuits.run import Experiment, main

EXPERIMENT = Experiment(name="french_qwen35_9b", behavior="french", model="Qwen/Qwen3.5-9B")


def run(device: str, out: Path, batch_size: int) -> dict:
    return R.run(replace(EXPERIMENT, batch_size=batch_size), device, out)


def view(where: Path) -> dict:
    say = export.say
    circuit = json.loads((where / "circuit.json").read_text())
    evaluation = json.loads((where / "eval.json").read_text())
    k, held = circuit["k"], circuit["experiment"]["held"]
    total = sum(site["width"] for site in circuit["sites"])
    curve = {(row["k"], row["units"]): row for row in evaluation["curve"]}
    plain, found, fewer = curve[0, "none"], curve[k, "circuit"], curve[k // 10, "circuit"]
    random = [row for row in evaluation["curve"] if row["units"] == "random"]
    most = max(row["k"] for row in random)
    unmoved = all(row[name] == plain[name] for row in random for name in ("on", "off", "natural_off"))
    monitor = evaluation["monitor"]
    first = circuit["units"][0]
    top = circuit["units"][:k]
    late = sum(u["layer"] >= circuit["layers"] - 4 for u in top) / k
    findings = [
        f"Pushed, the first {say(k, 'count')} of {say(total, 'count')} units turn {say(found['on'], 'percent')} of "
        f"{say(held, 'count')} held-out replies French under an English system prompt and "
        f"{say(1 - found['off'], 'percent')} English under a French one.",
        f"On questions asked in French with no system prompt, they bring French replies from "
        f"{say(plain['natural_off'], 'percent')} to {say(found['natural_off'], 'percent')}.",
        f"The first {say(k // 10, 'count')} barely act, switching {say(fewer['on'], 'percent')} of English replies and "
        f"{say(1 - fewer['off'], 'percent')} of French ones; as many random units, up to {say(most, 'count')}, "
        f"{'switch none' if unmoved else 'switch some'}.",
        f"Read just before the reply, their level tells French replies from English ones at AUROC "
        f"{say(monitor['before'])} over {say(len(monitor['samples']), 'count')} replies.",
    ]
    takeaway = (
        f"{say(late, 'percent')} of the first {say(k, 'count')} units sit in the last 4 layers; the first is "
        f"attention neuron {first['neuron']} of layer {first['layer']}, labelled as writing French function words."
    )
    return export.view(
        EXPERIMENT.model,
        "How few units switch Qwen3.5-9B between French and English?",
        findings,
        [export.circuit(takeaway=takeaway)],
    )


if __name__ == "__main__":
    main(EXPERIMENT)

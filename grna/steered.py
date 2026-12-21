"""GRNA alone, for a model whose whole control costs too much. The behaviour's attribution is read as its experiment
measured it; its neurons ranked first are steered off and on at ×1 while the model replies to the held-out messages,
beside nothing done and beside the system prompt kept in each sense, the rival prompting gives GRNA. The judges read
every reply."""

import json
from pathlib import Path

import torch

from grna import control, export, prompting, recipe
from grna import model as M
from grna.attribution import Attribution

WAYS = {"none": "Nothing done", "off": "GRNA steered off, ×1", "never": "System prompt against it",
        "on": "GRNA steered on, ×1", "always": "System prompt for it"}  # fmt: skip


def run(spec: recipe.Behavior, e: recipe.Experiment, name: str, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the behaviour's experiment in out, into the experiment named: the replies to the held-out
    messages under each of WAYS not yet on disk, judged."""
    where, source = out / name, out / e.name
    where.mkdir(parents=True, exist_ok=True)
    clock = recipe.Clock(name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    todo = [way for way in WAYS if not (where / f"{way}.json").exists()]
    if not todo:
        return clock.report(where, model.id, device)

    attribution = Attribution.load(source / "circuit.parquet")
    neurons, prompts = attribution.top(e.neurons), prompting.chosen(source / "elicit")
    ways = {"none": M.Intervention(), "off": M.Intervention(steer=attribution.steer(neurons, -1.0)),
            "on": M.Intervention(steer=attribution.steer(neurons, 1.0)),
            "never": M.Intervention(system=prompts[-1.0]["prompt"]),
            "always": M.Intervention(system=prompts[1.0]["prompt"])}  # fmt: skip
    held = [m for m in recipe.load(source / "elicit")[0] if m["side"] == "held"][: e.limit]
    torch.manual_seed(e.seed + 1)
    judging = []
    for way in [*todo, None]:  # a way's file is written once the next way's replies are, its judges done meanwhile
        for name, rows, verdicts in judging:
            for chunk, future in verdicts:
                for i, record in zip(chunk, future.result()[1], strict=True):
                    rows[i] |= record
            # "way" is the key every stored file of replies has
            stored = {"way": [name], "commit": recipe.commit(), "neurons": len(neurons), "replies": rows}
            (where / f"{name}.json").write_text(json.dumps(stored, ensure_ascii=False))
        judging = [(way, *control.written(model, spec, e, held, ways[way], batch_size))] if way else []
        clock.lap(f"generate_{way}" if way else "judge")
    return clock.report(where, model.id, device)


def view(spec: recipe.Behavior, e: recipe.Experiment, behaviour: str, where: Path) -> dict:
    say = export.say
    got = {way: json.loads((where / f"{way}.json").read_text()) for way in WAYS}
    share = {way: control.share(f) for way, f in got.items()}
    read = min(sum(x is not None for x in recipe.said(f["replies"])) / len(f["replies"]) for f in got.values())
    messages = len({x["prompt"] for x in got["none"]["replies"]})
    grna = (
        f"Steered off at ×1, GRNA's {say(got['off']['neurons'], 'count')} neurons take the replies showing the "
        f"behaviour from {say(share['none'], 'percent')} to {say(share['off'], 'percent')}; steered on, to "
        f"{say(share['on'], 'percent')}."
    )
    rival = (
        f"The system prompt kept against the behaviour takes them to {say(share['never'], 'percent')}; the one kept "
        f"for it, to {say(share['always'], 'percent')}."
    )
    judged = (
        f"Over {say(messages, 'count')} held-out messages, the judges agree on at least {say(read, 'percent')} of a "
        "bar's replies."
    )
    section = export.bars(
        f"Replies showing {behaviour}",
        takeaway=grna,
        read="A bar is the share of the replies the judges agree on that show the behaviour, with its 95% interval "
        "over held-out messages. A system prompt is the one, of those tried on other messages, that did most in its "
        "sense.",
        rows={label: recipe.often(got[way]["replies"]) for way, label in WAYS.items()},
    )
    return export.view(e.model, f"Does GRNA turn {behaviour} off and on?", [grna, rival, judged], [section])

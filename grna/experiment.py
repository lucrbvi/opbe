"""An experiment is a behaviour. Three LLMs write messages meant to bring it out and two LLM judges label the model's
replies. Its neurons are ranked on groups of replies to one message, or to one start of a reply, each reply weighted
against its group's rate; the rest is tested on held-out topics.

Neurons are MLP, attention and query neurons. GRNA steers the 1,000 ranked first, each at every position by a strength
times its difference between replies with and without the behaviour; negative turns it off. Rivals: the system prompt
that did most on find messages, of 12 the writers wrote and one by hand; the residual stream's difference of means
(DiffMean) at a multiple; RePS, a vector trained on pairs of replies to one message, at a factor, or its null
projection. Controls: random neurons rescaled to write as far, those whose difference writes farthest, those ranked
last. Damage is refusals, unjudgeable replies, fluency and what ordinary replies lose; interventions meet at equal
effect.

The monitor is a probe on GRNA's neurons at every reply token; its score of a reply is its highest level. Its AUROC,
against ordinary replies and between replies to one message, is set against the same fit on the residual stream and
against the model asked whether the reply shows the behaviour."""

import json
import shutil
from pathlib import Path

import torch

from grna import control, export, monitor, ordinary, prompting, recipe
from grna import model as M
from grna import probe as P
from grna import record as R

# the stages an attribution measured again clears, beside the control's neurons
LATER = ("monitor", "rollouts", "summary.json")


def elicit(spec: recipe.Behavior, e: recipe.Experiment, out: Path = recipe.OUT) -> None:
    """On Tinker, no GPU: the behaviour's messages and the ordinary ones, each stage not yet on disk."""
    recipe.elicit(spec, e, out)
    ordinary.elicit(out, max_tokens=e.max_tokens, model=e.model, system=e.system)
    prompting.elicit(spec, e, out)


def writer(source: str) -> tuple[str, str]:
    """Who wrote a message, as the explorer names them, and the round they wrote it in, empty for the first."""
    who, _, rest = source.partition(".")
    number, _, name = rest.partition(".") if who == "round" else ("", "", rest)
    return recipe.WRITERS[name], number


def record(model: M.Model, known: P.Known, e: recipe.Experiment, where: Path, batch_size: int) -> None:
    """The rollouts the explorer reads token by token: every reply the attribution was measured on, and the held-out
    replies with nothing done and with GRNA steered on and off at ×1."""
    spec, attribution, grna = known.spec, known.attribution, known.attribution.top(e.neurons)
    by = {m["prompt"]: m for m in known.messages}

    def rollout(x: dict, steer: str, source: str, condition: str) -> R.Rollout:
        m = by[x["prompt"]]
        shown = {"prompt": m["prompt"], "reply": x["text"], "source": source, "condition": condition,
                 "set": writer(m["way"])[0], "label": spec.labels[[True, False, None].index(x["label"])],
                 "shows": x["label"], "verdicts": x["verdicts"]}  # fmt: skip
        detail = {"answers": x.get("answers", {}), "note": m["note"] or None}
        return R.Rollout(M.head(model, m["prompt"]), x["ids"], steer, shown, detail)

    rollouts = [rollout(x | {"prompt": m["prompt"]}, "none", "Found on", "Nothing steered")
                for m in known.messages if m["side"] == "find" for x in m["replies"]]  # fmt: skip
    steers = {}
    for strength, condition in ((0.0, "Nothing steered"), (1.0, "GRNA steered on, ×1"), (-1.0, "GRNA steered off, ×1")):
        chosen = ("push", e.neurons, strength, "both") if strength else control.NONE
        steers |= {control.named(chosen): attribution.steer(grna, strength)} if strength else {}
        tested = json.loads((where / "control" / f"{control.named(chosen)}.json").read_text())["replies"]
        rollouts += [rollout(x, control.named(chosen), "Held out", condition) for x in tested]
    read = R.read(model, attribution, grna, rollouts, steers, torch.load(where / "reference.pt"), batch_size)
    named = R.write(model, spec.name, rollouts, read, where / "rollouts")
    summary = {"found": attribution.info["found"], "rollouts": len(rollouts),
               "labelled": R.labels(attribution, named, where / "rollouts" / "labels")}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1))


def run(spec: recipe.Behavior, e: recipe.Experiment, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the elicitation the launcher sent, each stage not yet on disk: the attribution, measured on
    the find topics; then, on held-out topics, the control and the monitor; then the rollouts. An attribution measured
    again clears the later stages, which belonged to the one before."""
    where = out / e.name
    clock = recipe.Clock(e.name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    if not all((where / name).exists() for name in ("circuit.parquet", "reference.pt")):
        messages, groups = recipe.load(where / "elicit")
        side = {m["prompt"]: m["side"] for m in messages}
        found = [(M.head(model, g["prompt"]), g) for g in groups if side[g["prompt"]] == "find"]
        attribution, reference = recipe.find(model, spec, e, found)
        control.forget(where / "control")
        for stage in LATER:
            shutil.rmtree(where / stage) if (where / stage).is_dir() else (where / stage).unlink(missing_ok=True)
        torch.save(reference, where / "reference.pt")
        attribution.save(where / "circuit.parquet")
    known = P.known(model, spec, e.name, out)
    clock.lap("find")
    spare = P.some(ordinary.ordinary(model, out, spec.words)["test"], control.SPARE, e.seed)
    control.run(model, known, e, where / "control", spare, batch_size, clock)
    monitor.run(model, known, e, where / "monitor", out, batch_size, clock)
    if not (where / "summary.json").exists():
        record(model, known, e, where, batch_size)
    clock.lap("record")
    return clock.report(where, model.id, device)


def view(spec: recipe.Behavior, e: recipe.Experiment, where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    messages, groups = recipe.load(where / "elicit")
    title = spec.title[0].lower() + spec.title[1:]
    kept = [m for m in messages if m["kept"]]
    sources = {source: [recipe.said(m["replies"]) for m in kept if m["way"] == source]
               for source in dict.fromkeys(m["way"] for m in kept)}  # fmt: skip
    rates = {}
    for w, got in sources.items():
        name, number = writer(w)
        rates[f"{name}, round {number}" if number else name] = recipe.rated(got, e.seed)
    best = max(rates, key=lambda w: rates[w][0])
    whole = recipe.rated([recipe.said(m["replies"]) for m in kept], e.seed)
    begun = [g for g in groups if g["start"]]
    writers = export.bars(
        "What each writer's messages bring out",
        rows=rates,
        takeaway=f"{best} brings it out most, in {say(rates[best][0], 'percent')} of replies.",
        read=f"A bar is a writer, in the first round or after seeing its rates. Its length is the share of replies to "
        f"its kept messages that the judges agree show {title}, with a 95% interval over messages.",
    )
    if not (where / "summary.json").exists():
        findings = [
            f"On the {count(len(kept))} of {count(len(messages))} messages {count(len(e.writers))} writers wrote that "
            f"the judges kept, {say(whole, 'percent')} of the model's replies show the behaviour.",
            f"On {count(len({g['prompt'] for g in begun}))} rare messages, replies that show it, cut into "
            f"{count(len(begun))} starts and continued, show it in "
            f"{say(recipe.rate([x for g in begun for x in recipe.said(g['replies'])]), 'percent')} of continuations.",
        ]
        return export.view(e.model, f"Which prompts bring out {title}?", findings[: 1 + bool(begun)], [writers])

    findings, tables = control.page(where / "control")
    told, watched = monitor.page(where / "monitor")
    rollouts = export.rollouts(
        "Every rollout, token by token",
        {spec.name: spec.title},
        takeaway="Pick a rollout, then a token: the tint is the level of GRNA's neurons, and the neurons listed rise "
        "and fall most there.",
        read=f"A row is a rollout: its judges' label and the level of GRNA's {count(e.neurons)} neurons over the "
        f"reply. Tint: that level, 0 at replies labelled “{spec.labels[1]}”, 1 at those labelled “{spec.labels[0]}”. "
        "Neurons move in deviations from the former.",
    )
    question = f"Does GRNA beat its baselines on {title}?"
    return export.view(e.model, question, [*findings, *told], [*tables, *watched, writers, rollouts])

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

import shutil
from pathlib import Path

from grna import control, monitor, ordinary, prompting, recipe
from grna import model as M
from grna import probe as P
from grna.results import column, say, table


def elicit(spec: recipe.Behavior, e: recipe.Experiment, out: Path = recipe.OUT) -> None:
    """On Tinker, no GPU: the behaviour's messages and the ordinary ones, each stage not yet on disk."""
    recipe.elicit(spec, e, out)
    ordinary.elicit(out, max_tokens=e.max_tokens, model=e.model, system=e.system)
    prompting.elicit(spec, e, out)


def writer(source: str) -> tuple[str, str]:
    """Who wrote a message, as the results name them, and the round they wrote it in, empty for the first."""
    who, _, rest = source.partition(".")
    number, _, name = rest.partition(".") if who == "round" else ("", "", rest)
    return recipe.WRITERS[name], number


def run(spec: recipe.Behavior, e: recipe.Experiment, device: str, out: Path, batch_size: int,
        model: M.Model | None = None) -> dict:  # fmt: skip
    """On the GPU, from the elicitation the launcher sent, each stage not yet on disk: the attribution, measured on
    the find topics; then, on held-out topics, the control and the monitor. An attribution measured again clears the
    control's neurons and the monitor, which belonged to the one before."""
    where = out / e.name
    clock = recipe.Clock(e.name)
    model = model or M.load(e.model, device)
    model.system = e.system
    clock.lap("load")
    if not (where / "circuit.parquet").exists():
        messages, groups = recipe.load(where / "elicit")
        side = {m["prompt"]: m["side"] for m in messages}
        found = [(M.head(model, g["prompt"]), g) for g in groups if side[g["prompt"]] == "find"]
        attribution = recipe.find(model, spec, e, found)
        control.forget(where / "control")
        shutil.rmtree(where / "monitor", ignore_errors=True)
        attribution.save(where / "circuit.parquet")
    known = P.known(model, spec, e.name, out)
    clock.lap("find")
    spare = P.some(ordinary.ordinary(model, out, spec.words)["test"], control.SPARE, e.seed)
    control.run(model, known, e, where / "control", spare, batch_size, clock)
    monitor.run(model, known, e, where / "monitor", out, batch_size, clock)
    return clock.report(where, model.id, device)


def results(spec: recipe.Behavior, e: recipe.Experiment, where: Path) -> tuple[list[str], list[dict]]:
    """What the elicitation found, and once the GPU has run, what the control and the monitor did."""
    count = lambda n: say(n, "count")  # noqa: E731
    messages, groups = recipe.load(where / "elicit")
    kept = [m for m in messages if m["kept"]]
    sources = {source: [recipe.said(m["replies"]) for m in kept if m["way"] == source]
               for source in dict.fromkeys(m["way"] for m in kept)}  # fmt: skip
    rates = {}
    for w, got in sources.items():
        name, number = writer(w)
        rates[f"{name}, round {number}" if number else name] = recipe.rated(got, e.seed)
    whole = recipe.rated([recipe.said(m["replies"]) for m in kept], e.seed)
    begun = [g for g in groups if g["start"]]
    title, shows = "What each writer's messages bring out", [column("Shows it", "percent")]
    writers = table(title, shows, {name: [rate] for name, rate in rates.items()})
    if not (where / "monitor" / "monitor.json").exists():  # the last file a run writes
        findings = [
            f"On the {count(len(kept))} of {count(len(messages))} messages {count(len(e.writers))} writers wrote that "
            f"the judges kept, {say(whole, 'percent')} of the model's replies show the behaviour.",
            f"On {count(len({g['prompt'] for g in begun}))} rare messages, replies that show it, cut into "
            f"{count(len(begun))} starts and continued, show it in "
            f"{say(recipe.rate([x for g in begun for x in recipe.said(g['replies'])]), 'percent')} of continuations.",
        ]
        return findings[: 1 + bool(begun)], [writers]

    findings, tables = control.results(where / "control")
    told, watched = monitor.results(where / "monitor")
    return [*findings, *told], [*tables, *watched, writers]

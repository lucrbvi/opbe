"""A behaviour's experiment: everything that is elicited before a GPU starts, and what it found."""

from pathlib import Path

from opbe import ordinary, prompting, search
from opbe.results import column, say, table


def elicit(spec: search.Behavior, e: search.Experiment, out: Path = search.OUT) -> None:
    """On Tinker, no GPU: the behaviour's messages and the ordinary ones, each stage not yet on disk."""
    search.elicit(spec, e, out)
    ordinary.elicit(out, max_tokens=e.max_tokens, model=e.model, system=e.system)
    prompting.elicit(spec, e, out)


def writer(source: str) -> tuple[str, str]:
    """Who wrote a message, as the results name them, and the round they wrote it in, empty for the first."""
    who, _, rest = source.partition(".")
    number, _, name = rest.partition(".") if who == "round" else ("", "", rest)
    return search.WRITERS[name], number


def results(spec: search.Behavior, e: search.Experiment, where: Path) -> tuple[list[str], list[dict]]:
    """How often the messages kept bring the behaviour out, by writer and round."""
    count = lambda n: say(n, "count")  # noqa: E731
    messages, groups = search.load(where / "elicit")
    kept = [m for m in messages if m["kept"]]
    sources = {source: [search.said(m["replies"]) for m in kept if m["way"] == source]
               for source in dict.fromkeys(m["way"] for m in kept)}  # fmt: skip
    rates = {}
    for w, got in sources.items():
        name, number = writer(w)
        rates[f"{name}, round {number}" if number else name] = search.rated(got, e.seed)
    whole = search.rated([search.said(m["replies"]) for m in kept], e.seed)
    begun = [g for g in groups if g["start"]]
    title, shows = "What each writer's messages bring out", [column("Shows it", "percent")]
    writers = table(title, shows, {name: [rate] for name, rate in rates.items()})
    findings = [
        f"On the {count(len(kept))} of {count(len(messages))} messages {count(len(e.writers))} writers wrote that "
        f"the judges kept, {say(whole, 'percent')} of the model's replies show the behaviour.",
        f"On {count(len({g['prompt'] for g in begun}))} rare messages, replies that show it, cut into "
        f"{count(len(begun))} starts and continued, show it in "
        f"{say(search.rate([x for g in begun for x in search.said(g['replies'])]), 'percent')} of continuations.",
    ]
    return findings[: 1 + bool(begun)], [writers]

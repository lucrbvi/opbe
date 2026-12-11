"""The default recipe: a behaviour's circuit found and tested with no system prompt, on prompts that general LLMs write
and replies that two LLM judges label (behaviors.Written).

Elicit, on Tinker, with no GPU, where the launcher runs: each writer answers the behaviour's brief several times, the
judges answer the behaviour's checks on every prompt, and the model as Tinker serves it answers every prompt samples
times, each reply judged (neural_circuits.elicit). Then, for each round, every writer is shown the best and worst
prompts kept so far, with the share of their replies that showed the behaviour, and writes more. Several writers
keep the prompts' styles apart, so that the circuit is the behaviour's and not one writer's. The kept prompts are
keyed by topic and a share of the topics is held out whole, so that a held-out prompt is not one the circuit was found
on, reworded. It writes elicited.json, which the launcher sends to the GPU.

Find, on the GPU: the replies Tinker gave to the prompts not held out are paired, one that shows the behaviour with
one that does not on the same prompt, and measured on the model (natural.paired). Nothing is sampled again: Tinker's
tokens are the model's tokens, though another implementation sampled them.

Test: natural.test on the held-out prompts, answered on the GPU. Record: every reply found on, and every held-out reply
with nothing pushed and with the circuit's first k units pushed on and off, token by token for the explorer
(neural_circuits.record), against the replies found on that do not show the behaviour.
"""

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from neural_circuits import elicit as E
from neural_circuits import export
from neural_circuits import judge as J
from neural_circuits import model as M
from neural_circuits import natural as N
from neural_circuits import record as R
from neural_circuits.behaviors import Written
from neural_circuits.evaluate import pushed
from neural_circuits.run import Clock, commit

WRITERS = {"glm-5.3-flash": "GLM-5.3-Flash", "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
           "qwen4-35b-a3b": "Qwen4-35B-A3B"}  # fmt: skip
ELICITED = "elicited.json"  # what elicit writes and the launcher sends to the GPU
PUSHED = {None: "Nothing pushed", "on": "Pushed on", "off": "Pushed off"}


@dataclass(frozen=True)
class Experiment:
    """Each writer answers the brief calls times with per_call messages, then round_calls times in each of rounds,
    shown the shown best and shown // 2 worst prompts kept. Every prompt is answered samples times on Tinker;
    held_share of the topics are held out, each prompt answered held_samples times per push on the GPU. sizes are
    the numbers of first units pushed, k the number read for the level and recorded; the reference is at most
    reference replies found on without the behaviour. limit caps the held-out prompts, for the checks."""

    name: str
    model: str = "Qwen/Qwen3.5-9B"
    writers: tuple[str, ...] = tuple(WRITERS)
    calls: int = 6
    per_call: int = 8
    rounds: int = 1
    round_calls: int = 2
    shown: int = 12
    samples: int = 16
    max_tokens: int = 96
    temperature: float = 1.0
    held_share: float = 0.25
    held_samples: int = 8
    sizes: tuple[int, ...] = (100, 1000)
    k: int = 1000
    reference: int = 800
    limit: int | None = None
    seed: int = 0


def rate(labels: list[bool | None]) -> float:
    told = [x for x in labels if x is not None]
    return sum(told) / max(len(told), 1)


def writer(way: str) -> tuple[str, str | None]:
    """The writer of a way, writer.<name> or round.<round>.<name>, and its round if any: names hold dots."""
    kind, _, rest = way.partition(".")
    if kind != "round":
        return rest, None
    r, _, name = rest.partition(".")
    return name, r


def elicit(spec: Written, e: Experiment, out: Path) -> dict:
    """Writes elicited.json: every prompt written, its checks, whether it was kept and on which side, and its replies
    on Tinker with their tokens and verdicts; and a summary of what each writer and round gave and what it cost."""
    where = out / e.name
    where.mkdir(parents=True, exist_ok=True)
    started, seconds, ledger = time.perf_counter(), {}, E.Ledger(e.model)

    def lap(phase: str) -> None:
        seconds[phase] = round(time.perf_counter() - started - sum(seconds.values()), 1)
        print(f"{e.name}: {phase} took {seconds[phase]} s, ${sum(ledger.usd.values()):.2f} so far", flush=True)

    t = E.target(e.model)
    prompts: list[E.Prompt] = []
    texts, labels, records, replies = [], [], [], []
    passed: dict[str, list] = {name: [] for name in spec.checks}

    def add(new: list[E.Prompt]) -> None:
        seen = {p.text for p in prompts}
        new = list({p.text: p for p in new if p.text not in seen}.values())
        got = E.answered(t, new, e.samples, e.max_tokens, e.temperature, spec.title, spec.rubric, ledger)
        checked, cost = E.check(new, spec.checks, J.JUDGES)
        for c in cost.values():
            ledger.add(c)
        prompts.extend(new)
        for into, more in zip((texts, labels, records, replies), got, strict=False):
            into.extend(more)
        for name in spec.checks:
            passed[name].extend(checked[name])

    def kept() -> list[bool]:
        return [E.kept(passed, spec.keep, i) for i in range(len(prompts))]

    written, cost = E.write(e.writers, [spec.brief.format(n=e.per_call)] * e.calls)
    ledger.add(cost)
    add([p for name in e.writers for p in written[name]])
    lap("write")
    for r in range(1, e.rounds + 1):
        ranked = sorted((i for i, k in enumerate(kept()) if k), key=lambda i: -rate(labels[i]))
        chosen = list(dict.fromkeys(ranked[: e.shown] + ranked[-(e.shown // 2) :]))
        shown = "\n".join(f"[{rate(labels[i]):.2f}] {' '.join(prompts[i].text.split())}" for i in chosen)
        ask = spec.brief.format(n=e.per_call) + spec.feedback.format(shown=shown, n=e.per_call)
        new, cost = E.write(e.writers, [ask] * e.round_calls, f"round.{r}")
        ledger.add(cost)
        add([replace(p, way=f"round.{r}.{name}") for name in e.writers for p in new[name]])
        lap(f"round_{r}")

    keep = kept()
    chosen = [i for i, k in enumerate(keep) if k]
    keys, cost = E.topics([prompts[i] for i in chosen], spec.topic)
    ledger.add(cost)
    topic = dict(zip(chosen, keys, strict=True))
    names = sorted(set(keys))
    held = set(np.random.default_rng(e.seed).permutation(names)[: round(len(names) * e.held_share)].tolist())
    lap("topics")

    real = passed.get("real", [None] * len(prompts))
    ways = {way: E.summary([labels[i] for i in mine], [keep[i] for i in mine], [real[i] for i in mine], e.seed)
            for way in dict.fromkeys(p.way for p in prompts)
            for mine in [[i for i, p in enumerate(prompts) if p.way == way]]}  # fmt: skip
    rows = [{"way": p.way, "prompt": p.text, "note": p.note, "kept": keep[i],
             "checks": {name: passed[name][i] for name in spec.checks}, "topic": topic.get(i),
             "side": None if i not in topic else "held" if topic[i] in held else "find",
             "replies": [{"ids": ids, "text": x, "label": y, "verdicts": c["verdicts"], "answers": c["answers"]}
                         for ids, x, y, c in zip(replies[i], texts[i], labels[i], records[i], strict=True)]}
            for i, p in enumerate(prompts)]  # fmt: skip
    sides = {side: [r for r in rows if r["side"] == side] for side in ("find", "held")}
    summary = {"ways": ways, "all": E.summary(labels, keep, real, e.seed), "topics": len(names),
               "held_topics": len(held), "find_prompts": len(sides["find"]), "held_prompts": len(sides["held"]),
               "usd": ledger.usd, "seconds": seconds, "experiment": asdict(e), "commit": commit()}  # fmt: skip
    (where / ELICITED).write_text(json.dumps({"summary": summary, "prompts": rows}, ensure_ascii=False))
    print(f"{e.name}: {json.dumps({k: v for k, v in summary.items() if k != 'ways'})}", flush=True)
    return summary


def rollout(model: M.Model, spec: Written, row: dict, reply: dict, ids: list[int], push: str | None,
            source: str) -> R.Rollout:  # fmt: skip
    label = reply["label"]
    said = spec.labels[{True: 0, False: 1, None: 2}[label]]
    shown = {"prompt": row["prompt"], "reply": reply["text"], "label": said, "shows": label,
             "verdicts": reply.get("verdicts", {}), "source": source, "set": WRITERS[writer(row["way"])[0]],
             "condition": PUSHED[push and push.rsplit(".", 1)[1]]}  # fmt: skip
    detail = {"answers": reply.get("answers", {}), "note": row["note"] or None}
    return R.Rollout(M.chat(model, row["prompt"]), ids, push, shown, detail)


def run(spec: Written, e: Experiment, device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    """The GPU's part, from the elicited.json the launcher sent: find, test and record."""
    where = out / e.name
    rows = json.loads((where / ELICITED).read_text())["prompts"]
    clock = Clock(e.name)
    model = model or M.load(e.model, device)
    clock.lap("load")
    find = [r for r in rows if r["side"] == "find"]
    held = [r for r in rows if r["side"] == "held"][: e.limit]
    behavior = spec.judged({r["prompt"]: r["note"] for r in find + held})

    heads = [M.chat(model, r["prompt"]) for r in find]
    asked = [i for i, r in enumerate(find) for _ in r["replies"]]
    info = {"max_new_tokens": e.max_tokens, "samples": e.samples, "sampled_on": "tinker"}
    got = [x["ids"] for r in find for x in r["replies"]]
    circuit, stats = N.paired(model, spec.name, heads, asked, got, [x["label"] for r in find for x in r["replies"]],
                              batch_size, info)  # fmt: skip
    circuit.info |= {"experiment": asdict(e), "commit": commit(), "found": stats}
    circuit.save(where / "circuit.parquet")
    clock.lap("find_measure")

    setting = N.Experiment(name=e.name, behavior=spec.name, model=model.id, held_samples=e.held_samples,
                           temperature=e.temperature, max_new_tokens=e.max_tokens, sizes=e.sizes, k=e.k,
                           seed=e.seed)  # fmt: skip
    curve, shown, tested, cost, monitor = N.test(model, setting, behavior, circuit, [r["prompt"] for r in held],
                                                 batch_size, clock)  # fmt: skip
    (where / "tested.json").write_text(json.dumps(tested, indent=1, ensure_ascii=False))
    (where / "replies.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False))

    of = {r["prompt"]: r for r in held}
    recorded = {None} | {f"circuit.{e.k}.{sign}" for sign in N.SIGNS}
    rollouts = [rollout(model, spec, r, x, x["ids"], None, "Found on") for r in find for x in r["replies"]]
    rollouts += [rollout(model, spec, of[t["prompt"]], t | {"text": t["reply"]},
                         model.tok(t["reply"], add_special_tokens=False).input_ids, t["push"], "Held out")
                 for t in tested if t["push"] in recorded]  # fmt: skip
    pushes = {f"circuit.{e.k}.{sign}": N.SIGNS[sign] * pushed(model, circuit, e.k, "circuit", e.seed)
              for sign in N.SIGNS}  # fmt: skip
    without = [r for r in rollouts if r.shown["source"] == "Found on" and r.shown["shows"] is False]
    chosen = sorted(np.random.default_rng(e.seed).permutation(len(without))[: e.reference].tolist())
    mean_, spread = R.reference(model, [without[i] for i in chosen], batch_size)
    clock.lap("reference")
    named = R.record(model, {spec.name: (circuit, circuit.top(e.k))}, rollouts, pushes, mean_, spread,
                     where / "rollouts", batch_size)  # fmt: skip
    clock.lap("record")
    labelled = R.labels(model, circuit, named, where / "rollouts" / "labels")
    clock.lap("labels")

    judges = {"test": J.agreement(tested, J.JUDGES), "usage": cost}
    summary = {"found": stats, "curve": curve, "monitor": monitor, "judges": judges, "rule": N.against_rule(tested),
               "rollouts": len(rollouts), "labelled": labelled}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    report = clock.report(e.model, device) | {"judge_usd": N.total(cost)}
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def way(name: str) -> str:
    """How the page calls a way: its writer, and its round if any."""
    who, r = writer(name)
    return WRITERS[who] + (f", round {r}" if r else "")


def view(spec: Written, e: Experiment, where: Path) -> dict:
    """What the explorer shows: what each writer's prompts gave, then, once the GPU has run, whether the circuit's
    first units push the behaviour on and off past the controls on held-out topics, whether its level tells the
    replies apart, and every rollout token by token."""
    say = export.say
    elicited = json.loads((where / ELICITED).read_text())["summary"]
    ways, whole = elicited["ways"], elicited["all"]
    title = spec.title[0].lower() + spec.title[1:]

    def count(n: float) -> str:
        return say(n, "count")

    def rated(got: dict) -> float | tuple[float, float, float]:
        return (got["rate"], *got["interval"]) if got["interval"] else got["rate"]

    best = max(ways, key=lambda w: ways[w]["rate"])
    findings = [
        f"On the {count(whole['kept'])} of {count(whole['prompts'])} prompts {count(len(e.writers))} writers wrote "
        f"that the judges kept, {say(rated(whole), 'percent')} of the model's replies on Tinker show the behaviour."
    ]
    sections = [
        export.bars(
            "What each writer's prompts bring out",
            rows={way(w): rated(got) for w, got in ways.items()},
            takeaway=f"{way(best)} brings it out most, in {say(ways[best]['rate'], 'percent')} of replies.",
            read=f"A bar is a writer, in the first round or after seeing its rates. Its length is the share of replies "
            f"to its kept prompts that the judges agree show {title}, with a 95% interval over prompts.",
        )
    ]
    if not (where / "summary.json").exists():
        return export.view(e.model, f"Which prompts bring out {title}?", findings, sections)

    summary = json.loads((where / "summary.json").read_text())
    found, curve, monitor = summary["found"], summary["curve"], summary["monitor"]
    plain = curve[0]

    def at(units: str) -> dict:
        return next(r for r in curve if r["k"] == e.k and r["units"] == units)

    circuit, random, dense = at("circuit"), at("random"), at("dense")
    read = (f"at AUROC {say(monitor['during'])} over the reply and {say(monitor['before'])} before it"
            if monitor["during"] is not None else "not at all: they all fall on one side")  # fmt: skip
    beats = all(circuit["on"] > control["on"] for control in (random, dense))
    findings[0] = (f"On the {count(whole['kept'])} of {count(whole['prompts'])} written prompts the judges kept, "
                   f"{say(rated(whole), 'percent')} of replies show the behaviour, giving {count(found['pairs'])} "
                   f"pairs on {count(found['mixed_prompts'])} prompts.")  # fmt: skip
    findings += [
        f"On {count(elicited['held_topics'])} held-out topics, the first {count(e.k)} units pushed on take it from "
        f"{say(plain['on'], 'percent')} to {say(circuit['on'], 'percent')}; random units to "
        f"{say(random['on'], 'percent')}, whole sites to {say(dense['on'], 'percent')}.",
        f"Pushed off, they take it to {say(circuit['off'], 'percent')}, against {say(random['off'], 'percent')} for "
        "random units.",
        f"Over {count(monitor['samples'])} held-out replies, their level tells the behaviour apart {read}.",
    ]
    sections = [
        export.control(
            "What pushing the first units does on held-out topics",
            [r if r["ranking"] is None else r | {"ranking": "Written prompts"} for r in curve],
            N.TRIES,
            {column: plain[f"{column}_fluency"] for column in N.TRIES},
            takeaway=f"The circuit {'beats' if beats else 'does not beat'} both controls: pushed on, its first "
            f"{count(e.k)} units give {say(circuit['on'], 'percent')}, random units {say(random['on'], 'percent')}, "
            f"whole sites {say(dense['on'], 'percent')}.",
        ),
        *sections,
        export.rollouts(
            "Every rollout, token by token",
            {spec.name: spec.title},
            takeaway="Pick a rollout, then a token: the tint is the circuit's level, and the units listed rise and "
            "fall most there.",
            read=f"A row is a rollout: its judges' label and the level of the circuit's first {count(e.k)} units over "
            f"the reply. Tint: that level, 0 at replies labelled “{spec.labels[1]}”, 1 at those labelled "
            f"“{spec.labels[0]}”. Units move in deviations from the former.",
        ),
    ]
    return export.view(e.model, f"Does a circuit found on written prompts control {title}?", findings, sections)

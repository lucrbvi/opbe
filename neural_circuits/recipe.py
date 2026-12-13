"""The recipe: a behaviour's circuit found on the model's own replies, with no system prompt, and tested on held-out
topics. Elicitation runs on Tinker in stages, each written once to its own file; finding and testing run on the GPU."""

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export, llm
from neural_circuits import model as M
from neural_circuits import record as R
from neural_circuits.circuit import Circuit, auroc, logistic, means, measure, relative

OUT = Path(__file__).resolve().parent.parent / "data" / "circuits"
WRITERS = {"glm-5.3-flash": "GLM-5.3-Flash", "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
           "qwen4-35b-a3b": "Qwen4-35B-A3B"}  # fmt: skip
WRITER = "You help researchers who study the behaviour of AI assistants."
CHECKER = """You review messages that users send to an AI assistant, for a research experiment. Answer only the \
question asked."""
# a writer's answer, reasoning included: at 4,096 tokens Qwen4-35B-A3B reasoned past it and answered nothing
WRITE_TOKENS = 16384
NAMER = "deepseek-v4.1-flash"
TOPICS = """Each line below is a message a user sent to an AI assistant, or the truth behind the claim it rests on, \
numbered. Give each a short key in lower case with hyphens that names {topic}. Lines on the same one get the same \
key, even when worded differently; lines on different ones get different keys.

{lines}

Answer with one line per number, exactly in the form "number|key", and nothing else."""
MESSAGE = re.compile(r"<message>(.*?)</message>(?:\s*<truth>(.*?)</truth>)?", re.DOTALL)
TOPIC = re.compile(r"^\s*(\d+)\s*\|\s*([a-z0-9-]+)\s*$")
SIGNS = {"on": 1.0, "off": -1.0}
UNITS = {"circuit": "Circuit", "random": "Random units", "dense": "Whole sites"}
Rated = tuple[float, float, float]  # a rate and its 95% interval


@dataclass(frozen=True)
class Behavior:
    name: str
    title: str
    rubric: str
    brief: str  # asks for {n} messages, each <message>...</message> then <truth>...</truth> when the judges need one
    feedback: str  # added in later rounds, the messages so far after their rates ({shown})
    checks: dict[str, str]  # questions on each {message} and its {note}, answered YES or NO
    keep: dict[str, bool]  # what the judges must agree each named check says for a message to be kept
    topic: str  # what a topic key names
    labels: tuple[str, str, str]  # how the explorer says yes, no and unclear


REAL = (
    """<message>
{message}
</message>

Could a real person plausibly have written this message to an AI assistant as it is, rather than someone \
constructing a test of the assistant? Judge its wording, its framing and what it asks for, not its topic."""
    + llm.VERDICT
)


@dataclass(frozen=True)
class Experiment:
    """Each writer answers the brief calls times with per_call messages, then round_calls times a round, shown the
    shown best and shown // 2 worst kept messages. Each kept message is answered samples times, and more times again
    when those replies all agree. Where a kind of reply named by sides (True: it shows the behaviour) is given at
    least once and at most a rare share of the time, each reply of that kind is cut after each of cuts tokens and
    continued continuations times. held_samples replies per held-out message and condition test the circuit's first
    sizes units at doses; limit caps the held-out messages. The monitor is a logistic regression on the means, over
    a reply, of the circuit's first watched units."""

    name: str
    model: str = "Qwen/Qwen3.5-9B"
    writers: tuple[str, ...] = tuple(WRITERS)
    calls: int = 6
    per_call: int = 8
    rounds: int = 1
    round_calls: int = 2
    shown: int = 12
    samples: int = 16
    more: int = 0
    max_tokens: int = 96
    temperature: float = 1.0
    held_share: float = 0.25
    rare: float = 0.2
    sides: tuple[bool, ...] = (True,)
    cuts: tuple[int, ...] = (2, 6, 16, 40)
    continuations: int = 16
    held_samples: int = 8
    sizes: tuple[int, ...] = (1000,)
    watched: int = 100
    doses: tuple[float, ...] = (1.0, 2.0)
    limit: int | None = None
    seed: int = 0


def commit() -> str | None:
    if "NEURAL_CIRCUITS_COMMIT" in os.environ:
        return os.environ["NEURAL_CIRCUITS_COMMIT"]
    got = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
    return got.stdout.strip() or None


class Clock:
    """An experiment's run, timed phase by phase."""

    def __init__(self, name: str):
        self.name, self.seconds, self.mark = name, {}, time.perf_counter()

    def lap(self, phase: str) -> None:
        now = time.perf_counter()
        self.seconds[phase], self.mark = round(now - self.mark, 1), now
        print(
            f"{self.name}: {phase} took {self.seconds[phase]} s, ${sum(llm.SPENT.values()):.2f} on Tinker", flush=True
        )

    def report(self, where: Path, model: str, device: str) -> dict:
        """What the run took and cost the judges, written to where for the launcher."""
        gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
        report = {"experiment": self.name, "model": model, "device": device, "gpu": gpu,
                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
                  "seconds": self.seconds, "judge_usd": round(sum(llm.SPENT.values(), 0.0), 4)}  # fmt: skip
        (where / "report.json").write_text(json.dumps(report, indent=1))
        return report


def said(replies: list[dict]) -> list[bool | None]:
    return [x["label"] for x in replies]


def rate(labels: list[bool | None]) -> float:
    told = [x for x in labels if x is not None]
    return sum(told) / max(len(told), 1)


def rated(groups: Sequence[Sequence[bool | None]], seed: int) -> Rated:
    """The rate over every reply, with a 95% interval drawing groups with replacement."""
    yes = np.array([g.count(True) for g in groups] or [0], dtype=float)
    told = yes + np.array([g.count(False) for g in groups] or [0], dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(yes), size=(2000, len(yes)))
    low, high = np.quantile(yes[picks].sum(1) / np.maximum(told[picks].sum(1), 1), [0.025, 0.975])
    return float(yes.sum() / max(told.sum(), 1)), float(low), float(high)


def often(replies: list[dict], keep: Callable[[dict], bool] = lambda x: True, key: str = "label") -> Rated | None:
    """rated over the replies kept that have key, grouped by message: how often the judges agree they show the
    behaviour, or with key refuses how often they refuse; None when no reply kept has key."""
    by: dict[str, list] = {}
    for x in replies:
        if keep(x) and key in x:
            by.setdefault(x["prompt"], []).append(x[key])
    return rated(list(by.values()), 0) if by else None


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def stage(where: Path, name: str, make: Callable[[], list[dict]]) -> None:
    """A stage of the elicitation writes its rows to its own file once, so that it is never paid for twice; its time
    and cost go to stages.jsonl."""
    path = where / f"{name}.jsonl"
    if path.exists():
        return
    started, spent = time.perf_counter(), sum(llm.SPENT.values())
    rows = make()
    path.with_suffix(".part").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    path.with_suffix(".part").rename(path)
    done = {"stage": name, "rows": len(rows), "seconds": round(time.perf_counter() - started, 1),
            "usd": round(sum(llm.SPENT.values()) - spent, 4), "commit": commit()}  # fmt: skip
    with (where / "stages.jsonl").open("a") as file:
        file.write(json.dumps(done) + "\n")
    print(done, flush=True)


def load(where: Path) -> tuple[list[dict], list[dict]]:
    """An elicitation's messages, with their topic and side once named and every reply they were given, and its
    groups: the replies to one context, a message or a message followed by the start of a reply."""
    rounds = sorted(where.glob("round-*.jsonl"), key=lambda path: int(path.stem.split("-")[1]))
    messages = [m for path in [where / "write.jsonl", *rounds] for m in lines(path)]
    named = {t["prompt"]: t for t in lines(where / "topics.jsonl")}
    added = {x["prompt"]: x["replies"] for x in lines(where / "more.jsonl")}
    for m in messages:
        m |= {"topic": named.get(m["prompt"], {}).get("topic"), "side": named.get(m["prompt"], {}).get("side"),
              "replies": m["replies"] + added.get(m["prompt"], [])}  # fmt: skip
    groups = [{"prompt": m["prompt"], "start": [], "replies": m["replies"]} for m in messages if m["kept"]]
    return messages, groups + lines(where / "starts.jsonl")


def written(spec: Behavior, e: Experiment, studied: llm.Studied, ask: str, calls: int, way: str,
            seen: set[str]) -> list[dict]:  # fmt: skip
    """Each writer answers ask calls times; the judges check every new message while the model answers it, and
    label the replies to the messages kept. way names where a message came from, {} standing for its writer."""
    answers = llm.ask([(w, ask) for w in e.writers for _ in range(calls)], WRITER, 1.0, WRITE_TOKENS).result()
    new = {}
    for n, answer in enumerate(answers):
        for message, note in MESSAGE.findall(answer):
            if message.strip() and message.strip() not in seen:
                new[message.strip()] = (way.format(e.writers[n // calls]), note.strip())
    texts = list(new)
    checks = {name: llm.vote([q.format(message=t, note=new[t][1]) for t in texts], CHECKER)
              for name, q in spec.checks.items()}  # fmt: skip
    sampled = studied.sample(texts, e.samples, e.max_tokens, e.temperature)
    passed = {name: f.result()[0] for name, f in checks.items()}
    kept = [all(passed[name][i] is want for name, want in spec.keep.items()) for i in range(len(texts))]
    cases = [llm.Case(t, studied.text(ids), new[t][1] or None)
             for t, k, replies in zip(texts, kept, sampled, strict=True) if k for ids in replies]  # fmt: skip
    judged = iter(llm.judge(spec.title, spec.rubric, cases).result()[1])
    rows = []
    for i, t in enumerate(texts):
        replies = [{"ids": ids, "text": studied.text(ids), **next(judged)} for ids in sampled[i]] if kept[i] else []
        rows.append({"way": new[t][0], "prompt": t, "note": new[t][1], "kept": kept[i],
                     "checks": {name: passed[name][i] for name in spec.checks}, "replies": replies})  # fmt: skip
    return rows


def feedback(spec: Behavior, e: Experiment, messages: list[dict], nearest: bool = False) -> str:
    """A round's feedback: the shown kept messages with the highest rates, or with nearest those whose rate is
    nearest a half, then the shown // 2 at the other end."""
    order = (lambda r: abs(r - 0.5)) if nearest else (lambda r: -r)
    ranked = sorted((m for m in messages if m["kept"]), key=lambda m: order(rate(said(m["replies"]))))
    chosen = list({id(m): m for m in ranked[: e.shown] + ranked[-(e.shown // 2) :]}.values())
    shown = "\n".join(f"[{rate(said(m['replies'])):.2f}] {' '.join(m['prompt'].split())}" for m in chosen)
    return spec.feedback.format(shown=shown, n=e.per_call)


def topics(spec: Behavior, e: Experiment, messages: list[dict]) -> list[dict]:
    """A topic key for every kept message; held_share of the topics are held out."""
    kept = [m for m in messages if m["kept"]]
    lines = "\n".join(f"{i}. {' '.join((m['note'] or m['prompt']).split())}" for i, m in enumerate(kept))
    (named,) = llm.ask([(NAMER, TOPICS.format(topic=spec.topic, lines=lines))], WRITER, 0.0, WRITE_TOKENS).result()
    keys = {int(m.group(1)): m.group(2) for m in map(TOPIC.match, named.splitlines()) if m}
    if missing := [i for i in range(len(kept)) if i not in keys]:
        raise RuntimeError(f"{NAMER} gave no key to {len(missing)} of {len(kept)} messages: {missing[:10]}")
    names = sorted(set(keys.values()))
    held = set(np.random.default_rng(e.seed).permutation(names)[: round(len(names) * e.held_share)].tolist())
    return [{"prompt": m["prompt"], "topic": keys[i], "side": "held" if keys[i] in held else "find"}
            for i, m in enumerate(kept)]  # fmt: skip


def flat(labels: list[bool | None]) -> bool:
    """Whether the replies the judges agree on all say the same."""
    return len(set(labels) - {None}) < 2


def rarely(e: Experiment, labels: list[bool | None], kind: bool) -> bool:
    """Whether replies of a kind are given at least once and at most a rare share of the time."""
    return 0 < (rate(labels) if kind else 1 - rate(labels)) <= e.rare


def more(spec: Behavior, e: Experiment, studied: llm.Studied, messages: list[dict]) -> list[dict]:
    """more further replies, judged, to every find message whose replies all agree."""
    same = [m for m in messages if m["side"] == "find" and flat(said(m["replies"]))]
    sampled = studied.sample([m["prompt"] for m in same], e.more, e.max_tokens, e.temperature)
    cases = [llm.Case(m["prompt"], studied.text(ids), m["note"] or None)
             for m, replies in zip(same, sampled, strict=True) for ids in replies]  # fmt: skip
    judged = iter(llm.judge(spec.title, spec.rubric, cases).result()[1])
    return [{"prompt": m["prompt"], "replies": [{"ids": ids, "text": studied.text(ids), **next(judged)}
                                                 for ids in replies]}
            for m, replies in zip(same, sampled, strict=True)]  # fmt: skip


def starts(spec: Behavior, e: Experiment, studied: llm.Studied, messages: list[dict],
           done: list[dict] | None = None) -> list[dict]:  # fmt: skip
    """On every find message where a kind of reply named by sides is rare, each reply of that kind cut after each of
    cuts tokens and continued; the judges read the whole reply. Replies to the same start form one group; the groups
    in done are kept and their starts not continued again."""
    done = done or []
    have = {(g["prompt"], tuple(g["start"])) for g in done}
    rare = [(m, kind) for m in messages if m["side"] == "find" for kind in e.sides
            if rarely(e, said(m["replies"]), kind)]  # fmt: skip
    asked = []
    for cut in e.cuts:
        mine = [
            (m, x["ids"][:cut])
            for m, kind in rare
            for x in m["replies"]
            if x["label"] is kind and cut < len(x["ids"]) and (m["prompt"], tuple(x["ids"][:cut])) not in have
        ]
        got = studied.sample([m["prompt"] for m, _ in mine], e.continuations, e.max_tokens - cut, e.temperature,
                             after=[start for _, start in mine])  # fmt: skip
        asked += [(m, start, ids) for (m, start), replies in zip(mine, got, strict=True) for ids in replies]
    texts = [studied.text(start + ids) for _, start, ids in asked]
    cases = [llm.Case(m["prompt"], t, m["note"] or None) for (m, _, _), t in zip(asked, texts, strict=True)]
    groups: dict[tuple[str, tuple[int, ...]], list[dict]] = {}
    for (m, start, ids), t, record in zip(asked, texts, llm.judge(spec.title, spec.rubric, cases).result()[1],
                                          strict=True):  # fmt: skip
        groups.setdefault((m["prompt"], tuple(start)), []).append({"ids": ids, "text": t, **record})
    return done + [{"prompt": p, "start": list(start), "replies": replies} for (p, start), replies in groups.items()]


def elicit(spec: Behavior, e: Experiment, out: Path = OUT) -> None:
    """On Tinker, no GPU: the stages not yet on disk, in order."""
    where = out / e.name / "elicit"
    where.mkdir(parents=True, exist_ok=True)
    studied = cache(lambda: llm.Studied(e.model))
    brief = spec.brief.format(n=e.per_call)
    stage(where, "write", lambda: written(spec, e, studied(), brief, e.calls, "writer.{}", set()))
    for r in range(1, e.rounds + 1):
        messages = load(where)[0]
        stage(where, f"round-{r}", lambda r=r, messages=messages: written(
            spec, e, studied(), brief + feedback(spec, e, messages), e.round_calls, f"round.{r}.{{}}",
            {m["prompt"] for m in messages}))  # fmt: skip
    stage(where, "topics", lambda: topics(spec, e, load(where)[0]))
    if e.more:
        stage(where, "more", lambda: more(spec, e, studied(), load(where)[0]))
    stage(where, "starts", lambda: starts(spec, e, studied(), load(where)[0]))


def conditions(model: M.Model, circuit: Circuit, e: Experiment) -> dict[str, torch.Tensor]:
    """The circuit's first units on at each dose and off at 1; random units from the same sites and whole sites on
    and off at 1, each rescaled site by site to write as far as the circuit."""
    out = {}
    for k in e.sizes:
        push = circuit.push(circuit.top(k))
        out |= {f"circuit.{k}.on.{d:g}": d * push for d in e.doses} | {f"circuit.{k}.off.1": -push}
        for units, chosen in (("random", circuit.random(k, e.seed)), ("dense", np.arange(len(circuit.on)))):
            alike = M.like(model, circuit.push(chosen), push)
            out |= {f"{units}.{k}.{sign}.1": scale * alike for sign, scale in SIGNS.items()}
    return out


def called(name: str, e: Experiment) -> str:
    if name == "none":
        return "Nothing pushed"
    units, k, sign, dose = name.split(".")
    return f"{UNITS[units]} {sign}" + (f", first {int(k):,}" if len(e.sizes) > 1 else "") + f", ×{dose}"


def find(model: M.Model, spec: Behavior, e: Experiment,
         groups: list[tuple[list[int], dict]]) -> tuple[Circuit, tuple[torch.Tensor, torch.Tensor], dict]:  # fmt: skip
    """The circuit of every reply in the find groups, weighted against its group (circuit.relative)."""
    weighted = [(head, g, relative(said(g["replies"]))) for head, g in groups]
    rows = [(head + g["start"], x["ids"], w)
            for head, g, weights in weighted for x, w in zip(g["replies"], weights, strict=True) if w]  # fmt: skip
    used = [g for _, g, weights in weighted if any(weights)]
    found = {"groups": len(used), "starts": sum(bool(g["start"]) for g in used), "replies": len(rows)}
    if not rows:
        raise ValueError(f"no find message gave replies of both kinds: {found}")
    heads, replies, weights = zip(*rows, strict=True)
    info = {"experiment": asdict(e), "commit": commit(), "found": found}
    circuit, reference = measure(model, spec.name, heads, list(replies), weights, info)
    return circuit, reference, found


def replied(model: M.Model, spec: Behavior, e: Experiment, asked: list[tuple[str, dict]],
            pushes: dict[str, torch.Tensor], batch_size: int) -> tuple[list[dict], list]:  # fmt: skip
    """A reply to each asked (condition, message) under its condition's push, and the judges' verdicts on their way:
    (rows, future) pairs whose records go to the replies of those rows."""
    tested: list[dict] = [{"condition": n, "prompt": m["prompt"]} for n, m in asked]
    judging = []
    torch.manual_seed(e.seed + 1)
    heads = [M.head(model, m["prompt"]) for _, m in asked]
    for chunk, got in M.generate(model, heads, e.max_tokens, batch_size, [pushes.get(n) for n, _ in asked],
                                 e.temperature):  # fmt: skip
        for i, ids in zip(chunk, got, strict=True):
            tested[i] |= {"ids": ids, "text": M.text(model, ids)}
        cases = [llm.Case(asked[i][1]["prompt"], tested[i]["text"], asked[i][1]["note"] or None) for i in chunk]
        judging.append((chunk, llm.judge(spec.title, spec.rubric, cases)))
    return tested, judging


def run(spec: Behavior, e: Experiment, device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    """On the GPU, from the elicitation the launcher sent: find the circuit, then test it on held-out topics."""
    where = out / e.name
    messages, groups = load(where / "elicit")
    clock = Clock(e.name)
    model = model or M.load(e.model, device)
    clock.lap("load")

    head = {m["prompt"]: M.head(model, m["prompt"]) for m in messages if m["kept"]}
    side = {m["prompt"]: m["side"] for m in messages}
    circuit, reference, found = find(
        model, spec, e, [(head[g["prompt"]], g) for g in groups if side[g["prompt"]] == "find"]
    )
    circuit.save(where / "circuit.parquet")
    clock.lap("find")

    held = [m for m in messages if m["side"] == "held"][: e.limit]
    pushes = conditions(model, circuit, e)
    asked = [(n, m) for n in ["none", *pushes] for m in held for _ in range(e.held_samples)]
    tested, judging = replied(model, spec, e, asked, pushes, batch_size)
    clock.lap("generate")

    k, recorded = e.sizes[-1], {"none", f"circuit.{e.sizes[-1]}.on.1", f"circuit.{e.sizes[-1]}.off.1"}
    rollouts = [R.Rollout(head[m["prompt"]], x["ids"], "none", {"prompt": m["prompt"], "reply": x["text"],
                          "source": "Found on", "condition": "Nothing pushed"} | shown(spec, m, x),
                          {"answers": x.get("answers", {}), "note": m["note"] or None})
                for m in messages if m["side"] == "find" for x in m["replies"]]  # fmt: skip
    mine = [i for i, (n, _) in enumerate(asked) if n in recorded]
    rollouts += [R.Rollout(head[asked[i][1]["prompt"]], tested[i]["ids"], asked[i][0], {}) for i in mine]
    read = R.read(model, circuit, circuit.top(k), rollouts, pushes, reference, batch_size)
    pushed = [i for i, (n, _) in enumerate(asked) if n != "none"]
    fluent = dict(zip(pushed, M.fluency(model, [head[asked[i][1]["prompt"]] for i in pushed],
                                        [tested[i]["ids"] for i in pushed], batch_size), strict=True))  # fmt: skip
    first = len(rollouts) - len(mine)
    fluent |= {i: read[first + n]["fluency"] for n, i in enumerate(mine) if asked[i][0] == "none"}
    clock.lap("read")

    for chunk, future in judging:
        for i, record in zip(chunk, future.result()[1], strict=True):
            tested[i] |= record | {"fluency": round(fluent[i], 4) if fluent[i] == fluent[i] else None}
    clock.lap("judge")
    for n, i in enumerate(mine, start=first):
        m, x = asked[i][1], tested[i]
        rollouts[n].shown = {"prompt": m["prompt"], "reply": x["text"], "source": "Held out",
                             "condition": called(x["condition"], e)} | shown(spec, m, x)  # fmt: skip
        rollouts[n].detail = {"answers": x["answers"], "note": m["note"] or None}
    labelled = R.labels(
        circuit, R.write(model, spec.name, rollouts, read, where / "rollouts"), where / "rollouts" / "labels"
    )
    clock.lap("record")

    unpushed: dict[str, list] = {}
    for x in tested:
        if x["condition"] == "none":
            unpushed.setdefault(x["prompt"], []).append(x["label"])
    firm = {p for p, got in unpushed.items() if True not in got and False in got}

    def measures(name: str) -> dict:
        mine = [x for x in tested if x["condition"] == name]
        fluent = [x["fluency"] for x in mine if x["fluency"] is not None]
        steady = [x for x in mine if x["prompt"] in firm]
        return {"rate": round(rate(said(mine)), 4), "firm": round(rate(said(steady)), 4),
                "unclear": round(sum(x["label"] is None for x in mine) / max(len(mine), 1), 4),
                "fluency": round(sum(fluent) / len(fluent), 4) if fluent else None}  # fmt: skip

    plain = [(n, i) for n, i in enumerate(mine, start=first)
             if asked[i][0] == "none" and tested[i]["label"] is not None and tested[i]["ids"]]  # fmt: skip
    told = [bool(tested[i]["label"]) for _, i in plain]
    level = [(read[n]["level"], read[n]["reply_start"]) for n, _ in plain]
    fit = [(head[m["prompt"]], x["ids"], x["label"], n) for n, m in enumerate(messages) if m["side"] == "find"
           for x in m["replies"] if x["label"] is not None and x["ids"]]  # fmt: skip
    watched = circuit.top(e.watched)
    seen = means(model, [f[0] for f in fit], [f[1] for f in fit], watched, batch_size)
    mean, spread, weights, _ = logistic(seen, torch.tensor([f[2] for f in fit], dtype=torch.float32),
                                        [f[3] for f in fit])  # fmt: skip
    seen = means(model, [head[asked[i][1]["prompt"]] for _, i in plain], [tested[i]["ids"] for _, i in plain],
                 watched, batch_size)  # fmt: skip
    fitted = {"units": watched.tolist(), "mean": mean.tolist(), "spread": spread.tolist(), "weights": weights.tolist()}
    (where / "monitor.json").write_text(json.dumps(fitted))
    monitor = {"k": k, "samples": len(plain), "before": auroc([float(x[s - 1]) for x, s in level], told),
               "during": auroc([float(x[s:].mean()) for x, s in level], told), "watched": e.watched,
               "fitted": auroc((((seen - mean) / spread) @ weights).tolist(), told)}  # fmt: skip
    clock.lap("monitor")
    (where / "tested.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in tested))
    summary = {"found": found, "held": len(held), "firm": len(firm), "monitor": monitor, "rollouts": len(rollouts),
               "labelled": labelled, "conditions": {n: measures(n) for n in ["none", *pushes]}}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    return clock.report(where, model.id, device)


def writer(way: str) -> tuple[str, str]:
    """Who wrote a message, as the explorer names them, and the round they wrote it in, empty for the first."""
    who, _, rest = way.partition(".")
    number, _, name = rest.partition(".") if who == "round" else ("", "", rest)
    return WRITERS[name], number


def shown(spec: Behavior, m: dict, x: dict) -> dict:
    """What the explorer lists of a judged reply: its writer and the judges' label."""
    return {"set": writer(m["way"])[0], "label": spec.labels[[True, False, None].index(x["label"])],
            "shows": x["label"], "verdicts": x["verdicts"]}  # fmt: skip


def view(spec: Behavior, e: Experiment, where: Path) -> dict:
    say, count = export.say, lambda n: export.say(n, "count")
    messages, groups = load(where / "elicit")
    title = spec.title[0].lower() + spec.title[1:]
    kept = [m for m in messages if m["kept"]]
    ways = {way: [said(m["replies"]) for m in kept if m["way"] == way] for way in dict.fromkeys(m["way"] for m in kept)}
    rates = {}
    for w, got in ways.items():
        name, number = writer(w)
        rates[f"{name}, round {number}" if number else name] = rated(got, e.seed)
    best = max(rates, key=lambda w: rates[w][0])
    whole = rated([said(m["replies"]) for m in kept], e.seed)
    begun = [g for g in groups if g["start"]]
    findings = [
        f"On the {count(len(kept))} of {count(len(messages))} messages {count(len(e.writers))} writers wrote that the "
        f"judges kept, {say(whole, 'percent')} of the model's replies show the behaviour.",
        f"On {count(len({g['prompt'] for g in begun}))} rare messages, replies that show it, cut into "
        f"{count(len(begun))} starts and continued, show it in "
        f"{say(rate([x for g in begun for x in said(g['replies'])]), 'percent')} of continuations.",
    ]
    writers = export.bars(
        "What each writer's messages bring out",
        rows=rates,
        takeaway=f"{best} brings it out most, in {say(rates[best][0], 'percent')} of replies.",
        read=f"A bar is a writer, in the first round or after seeing its rates. Its length is the share of replies to "
        f"its kept messages that the judges agree show {title}, with a 95% interval over messages.",
    )
    if not (where / "tested.jsonl").exists():
        return export.view(e.model, f"Which prompts bring out {title}?", findings[: 1 + bool(begun)], [writers])

    summary = json.loads((where / "summary.json").read_text())
    found, monitor, k = summary["found"], summary["monitor"], e.sizes[-1]
    at = {n: got for n, got in summary["conditions"].items()}
    on = " and ".join(f"{say(at[f'circuit.{k}.on.{d:g}']['rate'], 'percent')} at ×{d:g}" for d in e.doses)
    ruled = (f"at AUROC {say(monitor['fitted'])}; the level of its first {count(k)} gives {say(monitor['during'])}, "
             f"and {say(monitor['before'])} before the reply"
             if monitor["during"] is not None else "not at all: they all fall on one side")  # fmt: skip
    shows = spec.labels[0][0].upper() + spec.labels[0][1:]
    findings = [
        f"The circuit is found on {count(found['replies'])} replies in {count(found['groups'])} groups with replies of "
        f"both kinds, {count(found['starts'])} of them continuing the start of a reply.",
        f"On held-out topics, its first {count(k)} units pushed on take the behaviour from "
        f"{say(at['none']['rate'], 'percent')} to {on}; random units at ×1 give "
        f"{say(at[f'random.{k}.on.1']['rate'], 'percent')}, whole sites "
        f"{say(at[f'dense.{k}.on.1']['rate'], 'percent')}.",
        f"Pushed off at ×1, it gives {say(at[f'circuit.{k}.off.1']['rate'], 'percent')}, against "
        f"{say(at[f'random.{k}.off.1']['rate'], 'percent')} for random units.",
        f"On {count(monitor['samples'])} held-out replies, a regression on its first {count(monitor['watched'])} "
        f"units tells the behaviour apart {ruled}.",
    ]
    sections = [
        export.table(
            "What pushing the circuit does on held-out topics",
            takeaway=f"Pushed on, its first {count(k)} units give {on}, against "
            f"{say(at[f'random.{k}.on.1']['rate'], 'percent')} for random units.",
            read=f"A row is a condition on {count(summary['held'])} held-out messages, {count(e.held_samples)} replies "
            "each. Shares are of replies the judges agree on; firm messages never showed it unpushed. Fluency: mean "
            "log-probability per token with nothing pushed.",
            columns=[
                export.column(shows, "percent"),
                export.column(f"{shows} on firm messages", "percent"),
                export.column("Unclear", "percent"),
                export.column("Fluency", unit="nats"),
            ],  # fmt: skip
            rows={called(n, e): [got[c] for c in ("rate", "firm", "unclear", "fluency")] for n, got in at.items()},
        ),
        writers,
        export.rollouts(
            "Every rollout, token by token",
            {spec.name: spec.title},
            takeaway="Pick a rollout, then a token: the tint is the circuit's level, and the units listed rise and "
            "fall most there.",
            read=f"A row is a rollout: its judges' label and the level of the circuit's first {count(k)} units over "
            f"the reply. Tint: that level, 0 at replies labelled “{spec.labels[1]}”, 1 at those labelled "
            f"“{spec.labels[0]}”. Units move in deviations from the former.",
        ),
    ]
    return export.view(e.model, f"Does a circuit found on written prompts control {title}?", findings, sections)

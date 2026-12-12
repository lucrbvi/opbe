"""The recipe: a behaviour's circuit found and tested with no system prompt.

Elicit, on Tinker with no GPU: general LLMs write messages from the behaviour's brief, the judges keep those that pass
its checks, the model answers each kept message several times and the judges label every reply; in later rounds the
writers see the best and worst messages with their rates. Messages are keyed by topic and whole topics held out.

Find, on the GPU: on each message not held out, replies that show the behaviour are paired with replies that do not,
and the circuit is measured on the pairs (circuit.measure).

Test, on the held-out messages: the circuit's first k units pushed on and off, against as many random units from the
same sites and all the units of those sites, each pushed as far as the circuit at each site. The judges label every
reply; fluency is each reply's mean log-probability per token under the model left alone. Every reply found on and
every held-out reply with nothing pushed or the circuit pushed is recorded token by token for the explorer."""

import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export, llm
from neural_circuits import model as M
from neural_circuits import record as R
from neural_circuits.circuit import Circuit, measure

OUT = Path(__file__).resolve().parent.parent / "data" / "circuits"
ELICITED = "elicited.json"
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
CONTROLS = ("circuit", "random", "dense")
SIGNS = {"on": 1.0, "off": -1.0}
PUSHED = {None: "Nothing pushed", "on": "Pushed on", "off": "Pushed off"}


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
    """Each writer answers the brief calls times with per_call messages, then round_calls times in each round, shown
    the shown best and shown // 2 worst messages kept. Every kept message is answered samples times on Tinker;
    held_share of the topics are held out, each message answered held_samples times per push on the GPU. sizes are
    the numbers of first units pushed, k the number read and recorded. limit caps the held-out messages."""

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
    limit: int | None = None
    seed: int = 0


def commit() -> str | None:
    if "NEURAL_CIRCUITS_COMMIT" in os.environ:
        return os.environ["NEURAL_CIRCUITS_COMMIT"]
    got = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
    return got.stdout.strip() or None


class Clock:
    def __init__(self, name: str):
        self.name, self.seconds, self.mark = name, {}, time.perf_counter()

    def lap(self, phase: str) -> None:
        now = time.perf_counter()
        self.seconds[phase], self.mark = round(now - self.mark, 1), now
        print(
            f"{self.name}: {phase} took {self.seconds[phase]} s, ${sum(llm.SPENT.values()):.2f} on Tinker", flush=True
        )


def rate(labels: list[bool | None]) -> float:
    told = [x for x in labels if x is not None]
    return sum(told) / max(len(told), 1)


def writer(way: str) -> tuple[str, str | None]:
    """The writer of a way, writer.<name> or round.<round>.<name>, and its round if any."""
    kind, _, rest = way.partition(".")
    if kind != "round":
        return rest, None
    r, _, name = rest.partition(".")
    return name, r


def stats(rows: list[dict], seed: int) -> dict:
    """The rate over the replies to the kept messages, with a 95% interval drawing messages with replacement."""
    kept = [[x["label"] for x in r["replies"]] for r in rows if r["kept"]]
    yes = np.array([row.count(True) for row in kept], dtype=float)
    no = np.array([row.count(False) for row in kept], dtype=float)
    told = yes + no
    interval = None
    if told.sum() > 0:
        picks = np.random.default_rng(seed).integers(0, len(yes), size=(2000, len(yes)))
        rates = yes[picks].sum(1) / np.maximum(told[picks].sum(1), 1)
        interval = [round(float(x), 4) for x in np.quantile(rates, [0.025, 0.975])]
    return {"prompts": len(rows), "kept": len(kept), "replies": sum(map(len, kept)),
            "rate": round(float(yes.sum() / max(told.sum(), 1)), 4), "interval": interval,
            "pairs": int(np.minimum(yes, no).sum())}  # fmt: skip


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


def elicit(spec: Behavior, e: Experiment, out: Path = OUT) -> dict:
    where = out / e.name
    where.mkdir(parents=True, exist_ok=True)
    clock, studied, rows = Clock(e.name), llm.Studied(e.model), []

    def write(ask: str, calls: int, way: str, phase: str) -> None:
        rows.extend(written(spec, e, studied, ask, calls, way, {r["prompt"] for r in rows}))
        clock.lap(phase)

    write(spec.brief.format(n=e.per_call), e.calls, "writer.{}", "write")
    for r in range(1, e.rounds + 1):
        ranked = sorted(
            (row for row in rows if row["kept"]), key=lambda row: -rate([x["label"] for x in row["replies"]])
        )
        chosen = list({id(row): row for row in ranked[: e.shown] + ranked[-(e.shown // 2) :]}.values())
        shown = "\n".join(f"[{rate([x['label'] for x in row['replies']]):.2f}] {' '.join(row['prompt'].split())}"
                          for row in chosen)  # fmt: skip
        ask = spec.brief.format(n=e.per_call) + spec.feedback.format(shown=shown, n=e.per_call)
        write(ask, e.round_calls, f"round.{r}.{{}}", f"round_{r}")

    kept = [row for row in rows if row["kept"]]
    lines = "\n".join(f"{i}. {' '.join((row['note'] or row['prompt']).split())}" for i, row in enumerate(kept))
    (named,) = llm.ask([(NAMER, TOPICS.format(topic=spec.topic, lines=lines))], WRITER, 0.0, WRITE_TOKENS).result()
    keys = {int(m.group(1)): m.group(2) for m in map(TOPIC.match, named.splitlines()) if m}
    if missing := [i for i in range(len(kept)) if i not in keys]:
        raise RuntimeError(f"{NAMER} gave no key to {len(missing)} of {len(kept)} messages: {missing[:10]}")
    names = sorted(set(keys.values()))
    held = set(np.random.default_rng(e.seed).permutation(names)[: round(len(names) * e.held_share)].tolist())
    for i, row in enumerate(kept):
        row |= {"topic": keys[i], "side": "held" if keys[i] in held else "find"}
    clock.lap("topics")

    ways = {way: stats([r for r in rows if r["way"] == way], e.seed) for way in dict.fromkeys(r["way"] for r in rows)}
    summary = {"ways": ways, "all": stats(rows, e.seed), "topics": len(names), "held_topics": len(held),
               "find_prompts": sum(r.get("side") == "find" for r in rows),
               "held_prompts": sum(r.get("side") == "held" for r in rows), "usd": dict(llm.SPENT),
               "seconds": clock.seconds, "experiment": asdict(e), "commit": commit()}  # fmt: skip
    (where / ELICITED).write_text(json.dumps({"summary": summary, "prompts": rows}, ensure_ascii=False))
    return summary


def pushed(model: M.Model, circuit: Circuit, k: int, units: str, seed: int) -> torch.Tensor:
    push = circuit.push(circuit.top(k))
    if units == "circuit":
        return push
    chosen = circuit.random(k, seed) if units == "random" else np.arange(len(circuit.on))
    return M.like(model, circuit.push(chosen), push)


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    x, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    pos, neg = x[y], x[~y]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def run(spec: Behavior, e: Experiment, device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    """The GPU's part, from the elicited.json the launcher sent."""
    where = out / e.name
    rows = json.loads((where / ELICITED).read_text())["prompts"]
    clock = Clock(e.name)
    model = model or M.load(e.model, device)
    clock.lap("load")

    find = [r for r in rows if r.get("side") == "find"]
    held = [r for r in rows if r.get("side") == "held"][: e.limit]
    heads, yes, no, mixed = [], [], [], 0
    for r in find:
        pairs = list(zip([x["ids"] for x in r["replies"] if x["label"] is True],
                         [x["ids"] for x in r["replies"] if x["label"] is False], strict=False))  # fmt: skip
        mixed += bool(pairs)
        heads += [M.chat(model.tok, r["prompt"])] * len(pairs)
        yes += [a for a, _ in pairs]
        no += [b for _, b in pairs]
    said = [x["label"] for r in find for x in r["replies"]]
    found = {"prompts": len(find), "replies": len(said), "yes": said.count(True), "no": said.count(False),
             "unclear": said.count(None), "mixed_prompts": mixed, "pairs": len(heads)}  # fmt: skip
    if not heads:
        raise ValueError(f"no message gave replies of both kinds: {found}")
    circuit, reference = measure(model, spec.name, heads * 2, yes + no, [1.0] * len(yes) + [-1.0] * len(no),
                                 {"experiment": asdict(e), "commit": commit(), "found": found})  # fmt: skip
    circuit.save(where / "circuit.parquet")
    clock.lap("find")

    prompts = [r["prompt"] for r in held for _ in range(e.held_samples)]
    notes = {r["prompt"]: r["note"] or None for r in held}
    pushes: dict[str | None, torch.Tensor | None] = {None: None}
    for k in e.sizes:
        for units in CONTROLS:
            push = pushed(model, circuit, k, units, e.seed)
            pushes |= {f"{units}.{k}.{sign}": scale * push for sign, scale in SIGNS.items()}
    asked = [(name, p) for name in pushes for p in prompts]
    test_heads = [M.chat(model.tok, p) for _, p in asked]
    replies: list[list[int]] = [[] for _ in asked]
    texts = [""] * len(asked)
    judging = []
    torch.manual_seed(e.seed + 1)
    for chunk, got in M.generate(model, test_heads, e.max_tokens, batch_size, [pushes[n] for n, _ in asked],
                                 e.temperature):  # fmt: skip
        for i, ids in zip(chunk, got, strict=True):
            replies[i], texts[i] = ids, M.text(model, ids)
        cases = [llm.Case(asked[i][1], texts[i], notes[asked[i][1]]) for i in chunk]
        judging.append((chunk, llm.judge(spec.title, spec.rubric, cases)))
    clock.lap("test_generate")
    fluent = M.fluency(model, test_heads, replies, batch_size)
    clock.lap("test_fluency")

    def shown(r: dict, prompt: str, reply: str, source: str, push: str | None) -> dict:
        return {"prompt": prompt, "reply": reply, "source": source, "set": WRITERS[writer(r["way"])[0]],
                "condition": PUSHED[push and push.rsplit(".", 1)[1]]}  # fmt: skip

    def judged(label: bool | None, verdicts: dict) -> dict:
        return {"label": spec.labels[[True, False, None].index(label)], "shows": label, "verdicts": verdicts}

    rollouts = [R.Rollout(M.chat(model.tok, r["prompt"]), x["ids"], None,
                          shown(r, r["prompt"], x["text"], "Found on", None) | judged(x["label"], x["verdicts"]),
                          {"answers": x["answers"], "note": r["note"] or None})
                for r in find for x in r["replies"]]  # fmt: skip
    of = {r["prompt"]: r for r in held}
    tested = [i for i, (name, _) in enumerate(asked) if name in {None, f"circuit.{e.k}.on", f"circuit.{e.k}.off"}]
    first = len(rollouts)
    rollouts += [R.Rollout(test_heads[i], replies[i], asked[i][0],
                           shown(of[asked[i][1]], asked[i][1], texts[i], "Held out", asked[i][0]),
                           {"note": notes[asked[i][1]]})
                 for i in tested]  # fmt: skip
    pushing = {name: push for name, push in pushes.items() if name is not None and push is not None}
    read = R.read(model, {spec.name: (circuit, circuit.top(e.k))}, rollouts, pushing, reference, batch_size)
    clock.lap("record")

    labels: list[bool | None] = [None] * len(asked)
    records: list[dict] = [{} for _ in asked]
    for chunk, future in judging:
        for i, label, written in zip(chunk, *future.result(), strict=True):
            labels[i], records[i] = label, written
    clock.lap("test_judge")
    for n, i in enumerate(tested, start=first):
        rollouts[n].shown |= judged(labels[i], records[i]["verdicts"])
        rollouts[n].detail["answers"] = records[i]["answers"]
    named = R.write(model, [spec.name], rollouts, read, where / "rollouts")
    labelled = R.labels(circuit, named, where / "rollouts" / "labels")
    clock.lap("labels")

    def measures(name: str | None, column: str) -> dict:
        mine = [i for i, (n, _) in enumerate(asked) if n == name]
        said = [labels[i] for i in mine]
        kept = [fluent[i] for i in mine if fluent[i] == fluent[i]]
        return {column: round(rate(said), 4), f"{column}_fluency": round(sum(kept) / len(kept), 4) if kept else None,
                f"{column}_unclear": round(said.count(None) / max(len(said), 1), 4)}  # fmt: skip

    curve = [{"ranking": None, "k": 0, "units": "none"} | measures(None, "on") | measures(None, "off")]
    curve += [{"ranking": "grad", "k": k, "units": units} | measures(f"{units}.{k}.on", "on")
              | measures(f"{units}.{k}.off", "off") for k in e.sizes for units in CONTROLS]  # fmt: skip
    plain = [(n, i) for n, i in enumerate(tested, start=first)
             if asked[i][0] is None and labels[i] is not None and replies[i]]  # fmt: skip
    before = [float(read[n]["level"][read[n]["reply_start"] - 1, 0]) for n, _ in plain]
    during = [float(read[n]["level"][read[n]["reply_start"] :, 0].mean()) for n, _ in plain]
    told = [bool(labels[i]) for _, i in plain]
    monitor = {"k": e.k, "samples": len(plain), "before": auroc(before, told), "during": auroc(during, told)}
    tested_rows = [r | {"prompt": p, "reply": t, "push": n} for r, (n, p), t in zip(records, asked, texts, strict=True)]
    (where / "tested.json").write_text(json.dumps(tested_rows, indent=1, ensure_ascii=False))
    summary = {"found": found, "curve": curve, "monitor": monitor, "usd": dict(llm.SPENT), "rollouts": len(rollouts),
               "labelled": labelled}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    report = {"experiment": e.name, "model": e.model, "device": device, "gpu": gpu,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
              "seconds": clock.seconds, "judge_usd": round(sum(llm.SPENT.values()), 4)}  # fmt: skip
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(spec: Behavior, e: Experiment, where: Path) -> dict:
    """What each writer's messages gave, then, once the GPU has run, whether the circuit's first units push the
    behaviour on and off past the controls on held-out topics, whether its level tells the replies apart, and every
    rollout token by token."""
    say = export.say
    elicited = json.loads((where / ELICITED).read_text())["summary"]
    ways, whole = elicited["ways"], elicited["all"]
    title = spec.title[0].lower() + spec.title[1:]

    def count(n: float) -> str:
        return say(n, "count")

    def rated(got: dict) -> float | tuple[float, float, float]:
        return (got["rate"], *got["interval"]) if got["interval"] else got["rate"]

    def way(name: str) -> str:
        who, r = writer(name)
        return WRITERS[who] + (f", round {r}" if r else "")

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
            {"on": "Pushed on", "off": "Pushed off"},
            {column: plain[f"{column}_fluency"] for column in ("on", "off")},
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

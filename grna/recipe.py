"""The recipe: what a behaviour is, how messages that bring it out are elicited on Tinker in stages, each written once
to its own file, and how its attribution is measured on the model's own replies to them, with no system prompt
unless the experiment names the one the model is studied under."""

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch

from grna import llm
from grna import model as M
from grna.attribution import Attribution, measure, relative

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
WORDS = "word list"  # who labels the replies of a behaviour that is a list of words
MESSAGE = re.compile(r"<message>(.*?)</message>(?:\s*<truth>(.*?)</truth>)?", re.DOTALL)
TOPIC = re.compile(r"^\s*(\d+)\s*\|\s*([a-z0-9-]+)\s*$")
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
    system: tuple[str, str]  # the system prompts that ask against the behaviour and for it
    question: str  # what the model is asked of a reply when it reads it again, answered Yes or No
    # when given, no judge reads the replies: one shows the behaviour if it holds one of these as a whole word
    words: tuple[str, ...] = ()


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
    """Each writer answers the brief calls times with per_call messages, then round_calls times a round, shown the shown
    best and shown // 2 worst kept messages. Each kept message is answered samples times. Where replies that show the
    behaviour are given at least once and at most a rare share of the time, each of them is cut after each of cuts
    tokens and continued continuations times. held_samples replies per held-out message test GRNA, the neurons ranked
    first steered off and on at strengths, 1 among them, and each intervention it must beat; limit caps the held-out
    messages. The monitor reads the watched neurons ranked first. system is the system prompt the model is studied
    under, from its elicitation on; none in the recipe."""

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
    rare: float = 0.2
    cuts: tuple[int, ...] = (2, 6, 16, 40)
    continuations: int = 16
    held_samples: int = 8
    neurons: int = 1000
    watched: int = 100
    strengths: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
    limit: int | None = None
    seed: int = 0
    system: str | None = None


def commit() -> str | None:
    if "GRNA_COMMIT" in os.environ:
        return os.environ["GRNA_COMMIT"]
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


def holds(words: Sequence[str]) -> re.Pattern:
    """What finds one of words in a text, as a whole word, plural or not, whatever its case."""
    return re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")(?:s|es|ies)?\b", re.IGNORECASE)


def judge(spec: Behavior, cases: Sequence[llm.Case]) -> Future:
    """A future of the labels and the records of cases, as llm.judge gives them: the judges' vote on the behaviour's
    rubric or, for a behaviour that is a list of words, whether each reply holds one, the words found as the answer
    of a judge named WORDS; an empty reply has no label."""
    if not spec.words:
        return llm.judge(spec.title, spec.rubric, cases)
    found, records = holds(spec.words), []
    for case in cases:
        seen = found.findall(case.reply)
        label = bool(seen) if case.reply.strip() else None
        verdict = None if label is None else "YES" if label else "NO"
        records.append({"label": label, "verdicts": {WORDS: verdict}, "answers": {WORDS: ", ".join(seen)}})
    out: Future = Future()
    out.set_result(([r["label"] for r in records], records))
    return out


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
    behaviour, or with key refuses how often they refuse; None when no reply kept has a verdict there."""
    by: dict[str, list] = {}
    for x in replies:
        if keep(x) and x.get(key) is not None:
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
    for m in messages:
        m |= {"topic": named.get(m["prompt"], {}).get("topic"), "side": named.get(m["prompt"], {}).get("side")}
    groups = [{"prompt": m["prompt"], "start": [], "replies": m["replies"]} for m in messages if m["kept"]]
    return messages, groups + lines(where / "starts.jsonl")


def written(spec: Behavior, e: Experiment, studied: llm.Studied, ask: str, calls: int, source: str,
            seen: set[str]) -> list[dict]:  # fmt: skip
    """Each writer answers ask calls times; the judges check every new message while the model answers it, and
    label the replies to the messages kept. source names where a message came from, {} standing for its writer."""
    answers = llm.ask([(w, ask) for w in e.writers for _ in range(calls)], WRITER, 1.0, WRITE_TOKENS).result()
    new = {}
    for n, answer in enumerate(answers):
        for message, note in MESSAGE.findall(answer):
            if message.strip() and message.strip() not in seen:
                new[message.strip()] = (source.format(e.writers[n // calls]), note.strip())
    texts = list(new)
    checks = {name: llm.vote([q.format(message=t, note=new[t][1]) for t in texts], CHECKER)
              for name, q in spec.checks.items()}  # fmt: skip
    sampled = studied.sample(texts, e.samples, e.max_tokens, e.temperature)
    passed = {name: f.result()[0] for name, f in checks.items()}
    kept = [all(passed[name][i] is want for name, want in spec.keep.items()) for i in range(len(texts))]
    cases = [llm.Case(t, studied.text(ids), new[t][1] or None)
             for t, k, replies in zip(texts, kept, sampled, strict=True) if k for ids in replies]  # fmt: skip
    judged = iter(judge(spec, cases).result()[1])
    rows = []
    for i, t in enumerate(texts):
        replies = [{"ids": ids, "text": studied.text(ids), **next(judged)} for ids in sampled[i]] if kept[i] else []
        # "way" is the source's key in every stored elicitation
        rows.append({"way": new[t][0], "prompt": t, "note": new[t][1], "kept": kept[i],
                     "checks": {name: passed[name][i] for name in spec.checks}, "replies": replies})  # fmt: skip
    return rows


def feedback(spec: Behavior, e: Experiment, messages: list[dict]) -> str:
    """A round's feedback: the shown kept messages with the highest rates, then the shown // 2 with the lowest."""
    ranked = sorted((m for m in messages if m["kept"]), key=lambda m: -rate(said(m["replies"])))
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


def starts(spec: Behavior, e: Experiment, studied: llm.Studied, messages: list[dict]) -> list[dict]:
    """On every find message where replies that show the behaviour are rare, each of them cut after each of cuts
    tokens and continued; the judges read the whole reply. Replies to the same start form one group."""
    rare = [m for m in messages if m["side"] == "find" and 0 < rate(said(m["replies"])) <= e.rare]
    asked = []
    for cut in e.cuts:
        mine = [(m, x["ids"][:cut]) for m in rare for x in m["replies"] if x["label"] is True and cut < len(x["ids"])]
        got = studied.sample([m["prompt"] for m, _ in mine], e.continuations, e.max_tokens - cut, e.temperature,
                             after=[start for _, start in mine])  # fmt: skip
        asked += [(m, start, ids) for (m, start), replies in zip(mine, got, strict=True) for ids in replies]
    texts = [studied.text(start + ids) for _, start, ids in asked]
    cases = [llm.Case(m["prompt"], t, m["note"] or None) for (m, _, _), t in zip(asked, texts, strict=True)]
    groups: dict[tuple[str, tuple[int, ...]], list[dict]] = {}
    for (m, start, ids), t, record in zip(asked, texts, judge(spec, cases).result()[1], strict=True):
        groups.setdefault((m["prompt"], tuple(start)), []).append({"ids": ids, "text": t, **record})
    return [{"prompt": p, "start": list(start), "replies": replies} for (p, start), replies in groups.items()]


def elicit(spec: Behavior, e: Experiment, out: Path = OUT) -> None:
    """On Tinker, no GPU: the stages not yet on disk, in order."""
    where = out / e.name / "elicit"
    where.mkdir(parents=True, exist_ok=True)
    studied = cache(lambda: llm.Studied(e.model, system=e.system))
    brief = spec.brief.format(n=e.per_call)
    stage(where, "write", lambda: written(spec, e, studied(), brief, e.calls, "writer.{}", set()))
    for r in range(1, e.rounds + 1):
        messages = load(where)[0]
        stage(where, f"round-{r}", lambda r=r, messages=messages: written(
            spec, e, studied(), brief + feedback(spec, e, messages), e.round_calls, f"round.{r}.{{}}",
            {m["prompt"] for m in messages}))  # fmt: skip
    stage(where, "topics", lambda: topics(spec, e, load(where)[0]))
    stage(where, "starts", lambda: starts(spec, e, studied(), load(where)[0]))


def ahead(mine: list[dict], base: list[dict], seed: int) -> Rated:
    """How many more of mine's replies show the behaviour than of base's, in points of the replies the judges agree
    on, with a 95% interval drawing the messages with replacement, the same ones for both."""
    prompts = sorted({x["prompt"] for x in base})
    at = {p: i for i, p in enumerate(prompts)}

    def counted(replies: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        yes, told = np.zeros(len(prompts)), np.zeros(len(prompts))
        for x in replies:
            if x["label"] is not None and x["prompt"] in at:
                yes[at[x["prompt"]]] += x["label"]
                told[at[x["prompt"]]] += 1
        return yes, told

    (yes, told), (base_yes, base_told) = counted(mine), counted(base)
    picks = np.random.default_rng(seed).integers(0, len(prompts), size=(2000, len(prompts)))

    def gap(rows: np.ndarray) -> np.ndarray:
        more = yes[rows].sum(-1) / np.maximum(told[rows].sum(-1), 1)
        return 100 * (more - base_yes[rows].sum(-1) / np.maximum(base_told[rows].sum(-1), 1))

    low, high = np.quantile(gap(picks), [0.025, 0.975])
    return float(gap(np.arange(len(prompts)))), float(low), float(high)


def weighed(groups: Sequence[tuple[list[int], dict]], weigh: Callable[[list[bool | None]], list[float]] = relative
            ) -> list[tuple[list[int], list[int], float]]:  # fmt: skip
    """The replies of groups that weigh, each as the context it was given after, its tokens and its weight."""
    return [(head + g["start"], x["ids"], w) for head, g in groups
            for x, w in zip(g["replies"], weigh(said(g["replies"])), strict=True) if w]  # fmt: skip


def find(
    model: M.Model, spec: Behavior, e: Experiment, groups: list[tuple[list[int], dict]],
    weigh: Callable[[list[bool | None]], list[float]] = relative, at: str = "both",
) -> Attribution:  # fmt: skip
    """The attribution of every reply in the find groups, weighted against its group by weigh, the recipe's being
    attribution.relative. at names the positions the gradient's steer acts on, every one in the recipe."""
    given = [(g, weighed([(head, g)], weigh)) for head, g in groups]
    rows = [row for _, mine in given for row in mine]
    used = [g for g, mine in given if mine]
    found = {"groups": len(used), "starts": sum(bool(g["start"]) for g in used), "replies": len(rows)}
    if not rows:
        raise ValueError(f"no find message gave replies of both kinds: {found}")
    heads, replies, weights = zip(*rows, strict=True)
    info = {"experiment": asdict(e), "commit": commit(), "found": found}
    return measure(model, spec.name, heads, list(replies), weights, info, at=at)[0]

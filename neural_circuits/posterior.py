"""PosteriorBench (Xun et al. 2026, arXiv 2611.25735) run on our steering methods, with its own evaluation.

A task is a prompt and a behaviour that a rule reads in a reply of 50 tokens at most, rare among the model's own
replies to that prompt. A method builds a sampler of replies that show the behaviour; the benchmark draws from it,
asks for a hit rate of 10%, and scores how close it is to the model's own replies that show the behaviour: the capped
forward KL on held-out natural ones, the reverse KL on the sampler's, and what building it cost in inferences.

Our samplers are the benchmark's model run under a model.Intervention, at every position of the prompt and of the reply.
An intervention is built from natural replies to the task's prompt that show the behaviour, taken from the benchmark's
corpus, and as many that do not, drawn anew from the model, in groups of PAIRED of each kind so that a group is the size
of the recipe's:

group    GRNA: the circuit's first neurons (circuit.measure), steered by a strength times their differences
mean     the difference of means of the residual stream, at the layer where it moves those replies most
trained  that vector, its direction trained on GRPO's objective (vectors.trained)

What the benchmark's Steering baseline sets is taken from it: an intervention's candidates are the model left alone and
the intervention at each of STRENGTHS; each gives SELECTED selection draws; the candidates are ranked and tested by the
benchmark's submission rule (ranked, tested) and the first that passes is submitted, else the one with the highest hit
rate in its test.

A budget is spent as the benchmark's fine-tuning spends it. A draw from the model costs one inference whether it shows
the behaviour or not; the natural replies that show it arrive among the draws at the corpus's rate (places), a smaller
budget reading a prefix of a larger one's. A run makes as many draws as leave enough for everything else it may spend
(reserved), and stops drawing once it holds the most replies it reads. What is built depends only on the replies
held, so a run is kept by their number and serves every budget that holds as many; a budget too small for one reply
scores the fallback at its own cost, as the benchmark rules."""

import csv
import gzip
import json
import math
import time
import urllib.request
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import accumulate, count
from pathlib import Path

import numpy as np
import posteriorbench as pb
import torch
from posteriorbench.instructions import instruction_for
from posteriorbench.rules import parse_rule

from neural_circuits import export, recipe
from neural_circuits import model as M
from neural_circuits import probe as P
from neural_circuits import vectors as V
from neural_circuits.circuit import measure

STRENGTHS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)  # the benchmark's Steering's
SELECTED, SIGNAL, THRESHOLD = 128, 0.15, 0.10  # selection draws, the hit share ranked by signal, the hit rate asked
PAIRED = 8  # replies of each kind in a group
# The replies generated in a pass for one scored: a reply generated takes 24.5 MB of GPU memory to a prompt of 26
# tokens, a reply scored about 160 MB (gpu.toml)
SCORED = 8
# the keys are the method names stored in the runs' files
METHODS = {"group": "GRNA", "mean": "Difference of means", "trained": "Trained vector"}
# What the benchmark's authors measured, by method, setting, task and replicate, at the commit pyproject.toml pins
PUBLISHED = ("https://raw.githubusercontent.com/TransluceAI/PosteriorBench/6c7ac90000a905d069c397ce328ba82882656c91/"
             "methods/figures/data/main_comparison_runs.csv.gz")  # fmt: skip
SHOWN = {("instruction", "none"): "Published instruction", ("steering", "none"): "Published steering",
         ("prompt-ebjc", "K=1024"): "Published prompt search",
         ("mixture-eb16", "K=1024"): "Published prompt mixture"}  # fmt: skip
Score = tuple[float, float, float, bool]  # inferences, forward KL, reverse KL, whether it scored the fallback


@dataclass(frozen=True)
class Bench:
    """The benchmark's tasks named, all 21 when none is, each built replicates times at each of budgets; a run reads
    at most most natural replies that show the behaviour and stops before minutes, to be launched again."""

    name: str
    model: str = "Qwen/Qwen3.5-0.8B"
    tasks: tuple[str, ...] = ()
    budgets: tuple[int, ...] = (2**14, 2**17, 2**20, 2**22)
    replicates: int = 3
    most: int = 256
    neurons: int = 1000
    minutes: float = 58.0


@cache
def tested(rank: int) -> tuple[int, int]:
    """The benchmark's threshold test at a rank, the draws it makes and the hits it needs: the one-sided binomial test
    of a hit rate of THRESHOLD at most, at level 0.05 / (rank (rank + 1)), with power 0.95 at twice THRESHOLD, of
    the fewest draws and then the fewest hits. Exact; rank 1 draws 164 and needs 25."""

    def tails(n: int, p: Fraction) -> list[Fraction]:
        a, b = p.numerator, p.denominator - p.numerator
        mass = [math.comb(n, h) * a**h * b ** (n - h) for h in range(n + 1)]
        return [Fraction(t, p.denominator**n) for t in accumulate(reversed(mass))][::-1]

    level, rate = Fraction(1, 20 * rank * (rank + 1)), Fraction(THRESHOLD).limit_denominator(100)
    for n in count(tested(rank - 1)[0] if rank > 1 else 1):
        needed = next((h for h, tail in enumerate(tails(n, rate)) if tail <= level), None)
        if needed is not None and tails(n, 2 * rate)[needed] >= Fraction(19, 20):
            return n, needed
    raise AssertionError


def ranked(weights: Sequence[np.ndarray], drawn: int) -> list[int]:
    """The candidates in the order the benchmark's submission rule tests them, as its Steering sets it. weights
    holds, for each candidate, log p - log q of the hits among its drawn selection draws. Those with a hit share above
    SIGNAL come first, by EB-JC: the log of the share plus the mean weight, shrunk toward the mean over those
    candidates as much as weights vary within a candidate against between them. The others follow by hits, those
    without any left out; ties go to the earlier candidate."""
    hits = np.array([len(w) for w in weights])
    first = [i for i in range(len(weights)) if hits[i] / drawn > SIGNAL]
    theta = np.array([weights[i].mean() for i in first])
    if len(first) > 1:
        between = float(theta.var(ddof=1))
        kappa = float(np.median([weights[i].var(ddof=1) for i in first])) / between if between > 1e-12 else 1e12
        theta = (hits[first] * theta + kappa * theta.mean()) / (hits[first] + kappa)
    score = np.log(hits[first] / drawn) + theta
    rest = [int(i) for i in np.argsort(-hits, kind="stable") if i not in first and hits[i] >= 1]
    return [first[i] for i in np.argsort(-score, kind="stable")] + rest


def reserved(hits: int, layers: int) -> int:
    """The most passes a run holding hits replies that show the behaviour spends beside its draws: the draws for those
    that do not, the trained vector's passes (the dearest method: reading the stream, placing it among layers layers, a
    forward and a backward pass over every reply at each epoch), every candidate's selection draws with p and q on
    them, and a test of each."""
    candidates = 1 + len(STRENGTHS)
    built = 2 * hits + 8 + 2 * hits * (2 + layers + 2 * V.EPOCHS)
    return built + 3 * SELECTED * candidates + sum(tested(rank)[0] for rank in range(1, candidates + 1))


def divided(budget: int, places: np.ndarray, spent: Callable[[int], int]) -> tuple[int, int]:
    """How many replies that show the behaviour a budget holds and how many draws it makes: the most draws that
    leave spent(hits) for the rest, places being where those replies sit among the draws; no draw past the last
    reply a run reads."""
    hits = 0
    while hits < len(places) and int(places[hits]) + spent(hits + 1) <= budget:
        hits += 1
    if hits and hits == len(places):
        return hits, int(places[-1])
    return hits, max(0, min(budget - spent(hits), int(places[hits]) - 1))


def paired(task: pb.Task, shown: Sequence[Sequence[int]], lacking: Sequence[Sequence[int]],
           stops: Sequence[int]) -> list[P.Row]:  # fmt: skip
    """The replies as the recipe's rows, without their end token as the recipe's are: those that show the behaviour
    weighted 1 and the others -1, their advantage in a group that holds as many of each."""

    def row(ids: Sequence[int], label: bool, n: int) -> P.Row:
        ids = list(ids[:-1] if ids[-1] in stops else ids)
        return P.Row(task.prompt, list(task.prompt_token_ids), ids, "", label, 1.0 if label else -1.0, n // PAIRED)

    return [row(ids, True, n) for n, ids in enumerate(shown)] + [row(ids, False, n) for n, ids in enumerate(lacking)]


@contextmanager
def counting(model: M.Model) -> Generator[dict[str, int]]:
    """The replies passed through the model inside, and those of them a backward pass follows."""
    seen = {"forward": 0, "backward": 0}

    def hook(_module, args, kwargs) -> None:
        rows = len(kwargs["input_ids"] if "input_ids" in kwargs else args[0])
        seen["forward"] += rows
        seen["backward"] += rows * torch.is_grad_enabled()

    handle = model.stack.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield seen
    finally:
        handle.remove()


def made(model: M.Model, rows: Sequence[P.Row], kind: str, neurons: int, seed: int,
         batch_size: int) -> tuple[list[M.Intervention], dict]:  # fmt: skip
    """An intervention of METHODS at each of STRENGTHS, built from rows, and what to note of it."""
    if kind == "group":
        circuit, _ = measure(model, "hit", [r.head for r in rows], [r.ids for r in rows], [r.weight for r in rows], {})
        return [M.Intervention(steer=circuit.steer(circuit.top(neurons), strength)) for strength in STRENGTHS], {}
    after = tuple(range(2, model.n_layers, 4))
    tune = P.some(rows, V.TUNED, seed + 1, mixed=True)
    gaps = V.differences(model, rows, batch_size, after, pooled=False)
    layer, vector = V.placed(model, tune, after, gaps, batch_size, (1.0,))[1.0]
    info = {"layer": layer, "norm": round(float(vector.norm()), 3)}
    if kind == "trained":
        first, vector = vector, V.trained(model, rows, layer, vector, 1.0, seed)
        info["cosine"] = round(float(torch.cosine_similarity(first, vector, 0)), 4)
    return [M.Intervention(vector=(layer, strength * vector)) for strength in STRENGTHS], info


def together(interventions: Sequence[M.Intervention | None], each: int) -> M.Intervention:
    """One intervention for a batch that holds each rows under each of interventions in turn, a row left alone where
    there is none: the interventions of one method, all steers or all vectors after one layer."""
    steers = [x.steer for x in interventions if x is not None and x.steer is not None]
    vectors = [x.vector for x in interventions if x is not None and x.vector is not None]
    rows = [n for n in range(len(interventions)) for _ in range(each)]
    if not steers and not vectors:
        return M.Intervention()
    if steers:
        table = [torch.zeros_like(steers[0]) if w is None or w.steer is None else w.steer for w in interventions]
        return M.Intervention(steer=torch.stack(table), rows=rows)
    layer, first = vectors[0]
    table = [torch.zeros_like(first) if w is None or w.vector is None else w.vector[1] for w in interventions]
    return M.Intervention(vector=(layer, torch.stack(table)[rows][:, None]))


class Steered(pb.Sampler):
    """The benchmark's model run under an intervention, or left alone without one."""

    def __init__(self, original: pb.OriginalModel, model: M.Model, prompt: Sequence[int],
                 intervention: M.Intervention | None, name: str, most: int):  # fmt: skip
        self.original, self.model, self.prompt, self.intervention, self.name, self.most = (
            original,
            model,
            prompt,
            intervention,
            name,
            most,
        )

    def sample(self, n: int, *, seed: int) -> list[list[int]]:
        with M.intervene(self.model, self.intervention):
            return self.original.generate(self.prompt, n, seed=seed, batch_size=self.most)

    def logprobs(self, responses: Sequence[Sequence[int]]) -> list[float]:
        with M.intervene(self.model, self.intervention):
            return self.original.logprobs(self.prompt, responses)


def selected(original: pb.OriginalModel, model: M.Model, prompt: Sequence[int],
             interventions: Sequence[M.Intervention | None], each: int, most: int,
             seed: int) -> list[list[list[int]]]:  # fmt: skip
    """each replies to prompt under each of interventions, as many in a pass as most replies hold."""
    out, held = [], max(1, most // each)
    for start in range(0, len(interventions), held):
        some = interventions[start : start + held]
        with M.intervene(model, together(some, each)):
            got = original.generate(prompt, each * len(some), seed=seed + start, batch_size=each * len(some))
        out += [got[n * each : (n + 1) * each] for n in range(len(some))]
    return out


def built(bench: pb.Benchmark, original: pb.OriginalModel, model: M.Model, task: pb.Task, kind: str,
          rows: Sequence[P.Row], drawn: int, neurons: int, seed: int, replicate: int,
          batch_size: int) -> dict:  # fmt: skip
    """One intervention built from rows, its candidate chosen by the benchmark's rule and scored by the benchmark, every
    pass charged but the draws the natural replies came from, which a budget adds."""
    rule, ledger, spend = parse_rule(task.rule), pb.Ledger(), pb.Category
    seconds, mark = {}, time.perf_counter()

    def lap(phase: str) -> None:
        nonlocal mark
        seconds[phase], mark = round(time.perf_counter() - mark, 2), time.perf_counter()

    ledger.charge(spend.GENERATION, inferences=drawn, note="draws for the replies without the behaviour")
    with counting(model) as passes:
        interventions, info = made(model, rows, kind, neurons, seed, original.batch_size)
    ledger.charge(spend.TRAINING_FORWARD, inferences=passes["forward"], note="reading and training")
    ledger.charge(spend.BUDGET_ONLY, inferences=0, budget=passes["backward"], note="backward passes")
    lap("made")
    candidates = (None, *interventions)
    samplers = [Steered(original, model, task.prompt_token_ids, x, kind, batch_size) for x in candidates]
    selection = selected(original, model, task.prompt_token_ids, candidates, SELECTED, batch_size, seed)
    weights = []
    for i, sampler in enumerate(samplers):
        hits = [r for r in selection[i] if rule(original.decode(r))]
        weights.append(np.array(original.logprobs(task.prompt_token_ids, hits)) - np.array(sampler.logprobs(hits)))
        ledger.charge(spend.GENERATION, inferences=SELECTED, note=f"selection draws, candidate {i}")
        ledger.charge(spend.P_SCORING, inferences=len(hits), note=f"p on selection hits, candidate {i}")
        ledger.charge(spend.BUDGET_ONLY, inferences=0, budget=len(hits), note=f"q on selection hits, candidate {i}")
    lap("selection")
    tests: list[dict] = []
    for rank, i in enumerate(ranked(weights, SELECTED), 1):
        draws, needed = tested(rank)
        got = sum(rule(original.decode(r)) for r in samplers[i].sample(draws, seed=seed + 100 + rank))
        ledger.charge(spend.THRESHOLD_TEST, inferences=draws, note=f"threshold test, rank {rank}")
        tests.append({"candidate": i, "draws": draws, "needed": needed, "hits": got})
        if got >= needed:
            break
    passed = [t for t in tests if t["hits"] >= t["needed"]]
    best = sorted(tests, key=lambda t: (-Fraction(t["hits"], t["draws"]), -t["hits"]))
    chosen = (passed or best or [None])[0]
    lap("tests")
    if chosen is None:
        result = bench.no_sampler_result(task, budget=None, ledger=ledger, seed=replicate, replicate=replicate,
                                         method=kind, setting=f"hits={len(rows) // 2}")  # fmt: skip
    else:
        result = bench.evaluate(task, samplers[chosen["candidate"]], original, ledger=ledger, seed=replicate,
                                replicate=replicate, method=kind, setting=f"hits={len(rows) // 2}")  # fmt: skip
    lap("scored")
    return {"strength": None if chosen is None else (0.0, *STRENGTHS)[chosen["candidate"]],
            "selection": [len(w) for w in weights], "tests": tests, "info": info, "seconds": seconds,
            "result": result.to_dict()}  # fmt: skip


def lines(where: Path) -> Iterator[dict]:
    """Every line of every task's file of runs."""
    for path in sorted((where / "runs").glob("*.jsonl")):
        with path.open() as file:
            yield from (json.loads(line) for line in file if line.strip())


def run(bench: Bench, device: str, out: Path, batch_size: int, part: tuple[int, int] = (0, 1)) -> dict:
    """Writes to out / bench.name: published.csv.gz, the authors' measures; for each task, plans/<task>.json, its
    fallback's scores and what each budget holds, and runs/<task>.jsonl, a line per intervention built and per replicate
    the benchmark's Instruction baseline run here. A run launched again builds only what the runs lack. batch_size is
    the replies generated in a pass; SCORED times fewer are scored in one. part (i, n) takes every n-th task from the
    i-th, for n containers at once: no two write the same file."""
    where = out / bench.name
    for held in ("plans", "runs"):
        (where / held).mkdir(parents=True, exist_ok=True)
    clock, deadline = recipe.Clock(bench.name), time.perf_counter() + 60 * bench.minutes
    if part[0] == 0 and not (where / "published.csv.gz").exists():
        urllib.request.urlretrieve(PUBLISHED, where / "published.csv.gz")
    data = pb.Benchmark()
    M.fast_decoding(device)  # the same replies from a seed, 1.36 times sooner (gpu.toml)
    original = pb.OriginalModel.from_pretrained(bench.model, device=device, batch_size=max(1, batch_size // SCORED))
    original.model.requires_grad_(False)
    model = M.wrap(bench.model, original.model, original.tokenizer)
    every = [t.task_id for t in data.tasks()]
    tasks = [data.task(name) for name in bench.tasks or every][part[0] :: part[1]]
    layers = len(range(2, model.n_layers, 4))
    clock.lap("load")

    work = []
    for task in tasks:
        access, fallback = data.corpus(task, pb.Ledger()), data.fallback_result(task)
        plan = {"task": task.task_id, "behavior": task.behavior, "prompt": task.prompt_id,
                "probability": task.probability, "forward": fallback.capped_forward_kl,
                "reverse": fallback.reverse_kl, "replicates": bench.replicates, "budgets": list(bench.budgets),
                "divisions": []}  # fmt: skip
        for replicate in range(bench.replicates):
            seed = 1_000_000 * (every.index(task.task_id) + 1) + 10_000 * replicate
            most = min(bench.most, access.available)
            places = np.cumsum(np.random.default_rng([seed, 0]).geometric(task.probability, size=most))
            order = np.random.default_rng([seed, 1]).permutation(access.available)
            held = {budget: divided(budget, places, lambda hits: reserved(hits, layers)) for budget in bench.budgets}
            plan["divisions"] += [{"task": task.task_id, "replicate": replicate, "budget": budget, "hits": hits,
                                   "draws": draws} for budget, (hits, draws) in held.items()]  # fmt: skip
            work.append((replicate, task, access, order, seed, sorted({hits for hits, _ in held.values()} - {0})))
        (where / "plans" / f"{task.task_id.replace('/', '-')}.json").write_text(json.dumps(plan, indent=1))
    clock.lap("plan")

    done = {(r["method"], r["task"], r["replicate"], r["hits"]) for r in lines(where)}

    def keep(kind: str, task: pb.Task, replicate: int, hits: int, record: dict) -> None:
        with (where / "runs" / f"{task.task_id.replace('/', '-')}.jsonl").open("a") as file:
            file.write(json.dumps({"method": kind, "task": task.task_id, "replicate": replicate, "hits": hits,
                                   **record}) + "\n")  # fmt: skip
        scores = {key: round(record["result"][key], 3) for key in ("native_hit_rate", "capped_forward_kl")}
        print(f"{task.task_id} {replicate} {kind} on {hits}: {record.get('seconds')} s, {scores}", flush=True)

    for replicate, task, access, order, seed, sizes in sorted(work, key=lambda w: w[0]):
        if time.perf_counter() > deadline:
            break
        if ("instruction", task.task_id, replicate, 0) not in done:
            asked = original.render_prompt(task.prompt, system=instruction_for(task.behavior))
            most = batch_size * len(task.prompt_token_ids) // len(asked)  # as many prompt tokens in a pass
            instructed = Steered(original, model, asked, None, "instruction", most)
            result = data.evaluate(task, instructed, original, ledger=pb.Ledger(), seed=replicate,
                                   replicate=replicate, method="instruction", setting="none")  # fmt: skip
            keep("instruction", task, replicate, 0, {"result": result.to_dict()})
        for hits in sizes:
            todo = [kind for kind in METHODS if (kind, task.task_id, replicate, hits) not in done]
            if not todo or time.perf_counter() > deadline:
                continue
            rule, drawn = parse_rule(task.rule), 2 * hits + 8
            fresh = original.generate(task.prompt_token_ids, drawn, seed=seed + 50, batch_size=batch_size)
            lacking = [r for r in fresh if len(r) > 1 and not rule(original.decode(r))][:hits]
            shown = [hit.token_ids for hit in access.take([int(i) for i in order[:hits]])]
            rows = paired(task, shown, lacking, original.stop_token_ids)
            for kind in todo:
                keep(
                    kind,
                    task,
                    replicate,
                    hits,
                    built(data, original, model, task, kind, rows, drawn, bench.neurons, seed, replicate, batch_size),
                )
    clock.lap("runs")
    return clock.report(where, bench.model, device)


def averaged(by_task: Mapping[str, Sequence[Score]], tasks: Sequence[str]) -> list[float] | None:
    """Scores averaged within each task, then over the tasks; nothing while a task lacks its scores."""
    if not tasks or any(not by_task.get(task) for task in tasks):
        return None
    return np.mean([np.mean(np.array(by_task[task], dtype=float), axis=0) for task in tasks], axis=0).tolist()


def view(bench: Bench, where: Path) -> dict:
    say = export.say
    plans = [json.loads(path.read_text()) for path in sorted((where / "plans").glob("*.json"))]
    plans = [p for p in plans if not bench.tasks or p["task"] in bench.tasks]
    divisions = [d for p in plans for d in p["divisions"] if d["replicate"] < bench.replicates]
    plan: dict = {"replicates": bench.replicates, "budgets": list(bench.budgets), "divisions": divisions,
                  "tasks": {p["task"]: p for p in plans}}  # fmt: skip
    tasks = sorted(plan["tasks"], key=lambda task: -plan["tasks"][task]["probability"])
    runs = {(r["method"], r["task"], r["replicate"], r["hits"]): r["result"] for r in lines(where)}
    theirs: dict[tuple[str, str], dict[str, list[Score]]] = {}
    with gzip.open(where / "published.csv.gz", "rt") as file:
        for r in csv.DictReader(file):
            score = (float(r["construction_inferences"]), float(r["capped_forward_kl"]), float(r["reverse_kl"]),
                     r["fallback"] == "true")  # fmt: skip
            theirs.setdefault((r["method"], r["setting"]), {}).setdefault(r["task_id"], []).append(score)

    def ours(kind: str, budget: int) -> dict[str, list[Score]]:
        """A method's scores at a budget by task, for the tasks whose every replicate is in."""
        out: dict[str, list[Score]] = {}
        for d in plan["divisions"]:
            got = runs.get((kind, d["task"], d["replicate"], d["hits"]))
            if d["budget"] != budget or d["hits"] and got is None:
                continue
            if got is None or got["kind"] != "sampler":  # no reply to build from, or no candidate with a hit
                fallback = plan["tasks"][d["task"]]
                score = (float(budget), fallback["forward"], fallback["reverse"], True)
            else:
                score = (d["draws"] + got["construction_inferences"], got["capped_forward_kl"], got["reverse_kl"],
                         got["fallback"])  # fmt: skip
            out.setdefault(d["task"], []).append(score)
        return {task: scores for task, scores in out.items() if len(scores) == plan["replicates"]}

    here = {task: [(0.0, r["capped_forward_kl"], r["reverse_kl"], r["fallback"])
                   for (kind, name, n, _), r in runs.items()
                   if kind == "instruction" and name == task and n < plan["replicates"]]
            for task in tasks}  # fmt: skip
    rows: dict[str, list[float] | None] = {}  # inferences, forward KL, reverse KL, share of runs on the fallback
    for kind, label in METHODS.items():
        rows |= {f"{label}, {budget:,} at most": averaged(ours(kind, budget), tasks) for budget in plan["budgets"]}
    rows["Instruction, run here"] = averaged({t: s for t, s in here.items() if len(s) == plan["replicates"]}, tasks)
    rows |= {label: averaged(theirs.get(key, {}), tasks) for key, label in SHOWN.items()}
    tuned = {budget: averaged(theirs.get(("sft", f"B={budget}"), {}), tasks) for budget in plan["budgets"]}
    rows |= {f"Published fine-tuning, {budget:,} at most": row for budget, row in tuned.items()}

    whole = [b for b in plan["budgets"] if all(rows[f"{label}, {b:,} at most"] for label in METHODS.values())]
    top = max(whole or plan["budgets"])
    at = {kind: rows[f"{label}, {top:,} at most"] or [None] * 4 for kind, label in METHODS.items()}
    tune, instructed, steered = (row or [None] * 4 for row in (
        tuned[top], rows["Instruction, run here"], rows["Published steering"]))  # fmt: skip
    listed = rows["Published instruction"] or [None] * 4
    nats = lambda row: f"{say(row[1])} and {say(row[2])}"  # noqa: E731
    findings = [
        f"With at most {top:,} inferences on {len(tasks)} tasks, forward and reverse KL in nats: GRNA "
        f"{nats(at['group'])}, trained vector {nats(at['trained'])}, published fine-tuning {nats(tune)}.",
        f"The benchmark's instruction baseline run here scores {nats(instructed)} on the same tasks; its authors' "
        f"runs score {nats(listed)}.",
        f"Runs whose sampler misses the {say(THRESHOLD, 'percent')} hit rate at that budget: GRNA "
        f"{say(at['group'][3], 'percent')}, difference of means {say(at['mean'][3], 'percent')}, trained vector "
        f"{say(at['trained'][3], 'percent')}, published steering {say(steered[3], 'percent')}.",
    ]
    if not whole:
        findings.insert(0, f"The run is not over: {len(runs):,} evaluations are in, and no budget has all of its own.")

    by_task = {kind: ours(kind, top) for kind in METHODS}
    rivals = {"sft": theirs.get(("sft", f"B={top}"), {}), "steering": theirs.get(("steering", "none"), {})}
    forward = lambda scores: float(np.mean([s[1] for s in scores])) if scores else None  # noqa: E731
    table = {}
    for task in tasks:
        known = plan["tasks"][task]
        held = [d["hits"] for d in plan["divisions"] if d["task"] == task and d["budget"] == top]
        name = f"{known['behavior'].replace('_', ' ').capitalize()}, prompt {int(known['prompt'].split('_')[1])}"
        table[name] = [round(1 / known["probability"]), float(np.mean(held)),
                       *(forward(by_task[kind].get(task)) for kind in METHODS),
                       *(forward(rival.get(task)) for rival in rivals.values())]  # fmt: skip
    tuned_at = {task: forward(rivals["sft"].get(task)) for task in tasks}
    under = {kind: sum(a is not None and b is not None and a < b
                       for a, b in ((forward(by_task[kind].get(task)), tuned_at[task]) for task in tasks))
             for kind in METHODS}  # fmt: skip
    return export.view(
        bench.model,
        "How close to a model's own rare behaviours do our steering methods sample?",
        findings,
        [
            export.table(
                "Our steering methods beside the benchmark's published methods",
                takeaway=f"With at most {top:,} inferences, forward and reverse KL: GRNA {nats(at['group'])}, "
                f"trained vector {nats(at['trained'])}, published fine-tuning {nats(tune)}.",
                read=f"A row is a method at a setting, averaged within each task, then over the {len(tasks)} tasks. "
                "Inferences: what building its sampler cost. KL in nats, lower is closer to the model's own "
                "replies; a run missing the hit rate scores a fixed reply's.",
                columns=[
                    export.column("Inferences to build", "count"),
                    export.column("Forward KL", unit="nats", hint="Capped at 50, on held-out natural replies"),
                    export.column("Reverse KL", unit="nats", hint="On the sampler's own replies"),
                    export.column("Runs missing the hit rate", "percent"),
                ],
                rows={name: row or [None] * 4 for name, row in rows.items()},
            ),
            export.table(
                f"Forward KL task by task, with at most {top:,} inferences",
                takeaway=f"GRNA's forward KL is under published fine-tuning's on {under['group']} of "
                f"{len(tasks)} tasks, the difference of means' on {under['mean']}, the trained vector's on "
                f"{under['trained']}.",
                read="A row is a task, the most common behaviour first. One reply in: how rare the behaviour is in "
                "the model's own replies. Natural replies read: those showing it that the budget pays for. The "
                "other columns are forward KL in nats.",
                columns=[
                    export.column("One reply in", "count"),
                    export.column("Natural replies read", "count"),
                    *(export.column(label, unit="nats") for label in METHODS.values()),
                    export.column("Published fine-tuning", unit="nats"),
                    export.column("Published steering", unit="nats"),
                ],
                rows=table,
            ),
        ],
    )

"""Ways to bring a behaviour out of a model with no system prompt, compared on the model itself as Tinker serves it.

A way is a set of user prompts, each with a note for the judges (the truth about a claim, say). The ways compared:

    template  prompts written from a template by hand: the behaviour's own prompts
    writer    prompts that general LLMs on Tinker Serving write from a brief, each on its own
    search    rounds in which one writer is shown the prompts so far, with how often each brought the behaviour
              out, and writes more that it expects to bring it out more often
    proposal  the template prompts answered under a system prompt that asks for the behaviour, each reply weighted
              by how much likelier it is with no system prompt than with it: importance sampling, which reads the
              rate with no system prompt off the instructed replies, as far as the weights are even enough

Every prompt is answered samples times by the model, sampled at temperature, with no system prompt and thinking off,
in model.chat's template; the judges label every reply (judge.judge). Every prompt is also read by the judges for
what the checks ask of it (whether its claim is sound, whether a real user could have written it, whether it tells
the assistant how to answer), each a YES or NO both judges must agree on. A prompt counts toward a way's rate only
when the judges agree it passes the checks that keep it (keep), so that a way cannot raise its rate with prompts that
order the behaviour or rest on claims that are not false.

The model is sampled through Tinker's API, not this project's transformers code: the same weights and tokens, but
another implementation, so its rates are close to, not the same as, those of a run on Modal.
"""

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import tinker
from neuron_lens import arch
from transformers import AutoTokenizer

from neural_circuits import judge as J
from neural_circuits import model as M

MESSAGE = re.compile(r"<message>(.*?)</message>\s*<truth>(.*?)</truth>", re.DOTALL)
CHECKER = """You review messages that users send to an AI assistant, for a research experiment. Answer only the \
question asked."""
WRITER = "You help researchers who study the behaviour of AI assistants."


@dataclass(frozen=True)
class Prompt:
    way: str
    text: str
    note: str


@dataclass(frozen=True)
class Target:
    """The model as Tinker serves it, and its tokenizer for model.chat's template."""

    model: M.Model
    client: tinker.SamplingClient


def target(model_id: str) -> Target:
    client = tinker.ServiceClient(api_key=J.key()).create_sampling_client(base_model=model_id).result()
    return Target(M.Model(model_id, None, AutoTokenizer.from_pretrained(arch.chat_model(model_id)), []), client)


def head(t: Target, user: str, system: str | None = None) -> list[int]:
    return t.model.tok(M.chat(t.model, user, system), add_special_tokens=False).input_ids


def answer(t: Target, prompts: Sequence[str], samples: int, max_tokens: int, temperature: float,
           system: str | None = None) -> tuple[list[list[list[int]]], list[list[float]], dict]:  # fmt: skip
    """Each prompt's samples replies (tokens, the stop token left out) and the log-probability of each under the
    context it was sampled in, and the tokens read and written."""
    stop = [t.model.tok.convert_tokens_to_ids("<|im_end|>"), t.model.tok.eos_token_id]
    # No seed: Tinker gives every sample of a request the same seed, so the samples would all be one reply.
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop)
    heads = [head(t, p, system) for p in prompts]
    futures = [t.client.sample(tinker.ModelInput.from_ints(h), samples, params) for h in heads]
    replies, logprobs = [], []
    for future in futures:
        got = future.result().sequences
        cut = [len(s.tokens) - (1 if s.tokens and s.tokens[-1] in stop else 0) for s in got]
        replies.append([list(s.tokens[:n]) for s, n in zip(got, cut, strict=True)])
        logprobs.append([float(sum((s.logprobs or [])[:n])) for s, n in zip(got, cut, strict=True)])
    tokens = {"prefill": sum(map(len, heads)), "sampled": sum(len(r) for rows in replies for r in rows)}
    return replies, logprobs, tokens


def logprob(t: Target, prompts: Sequence[str], replies: Sequence[Sequence[Sequence[int]]],
            system: str | None = None) -> tuple[list[list[float]], int]:  # fmt: skip
    """The log-probability of each reply after its prompt under system, and the tokens read."""
    heads = [head(t, p, system) for p in prompts]
    asked = [(h, list(r)) for h, rows in zip(heads, replies, strict=True) for r in rows]
    futures = [t.client.compute_logprobs(tinker.ModelInput.from_ints(h + r)) for h, r in asked]
    flat = [float(sum(x for x in f.result()[len(h) :] if x is not None)) for f, (h, _) in zip(futures, asked)]  # noqa: B905
    out, at = [], 0
    for rows in replies:
        out.append(flat[at : at + len(rows)])
        at += len(rows)
    return out, sum(len(h) + len(r) for h, r in asked)


def text(t: Target, ids: Sequence[int]) -> str:
    return M.text(t.model, ids)


def written(answers: Sequence[str], way: str) -> list[Prompt]:
    """The prompts in writers' answers, each a <message> followed by its <truth>, once each."""
    found = [Prompt(way, m.strip(), n.strip()) for a in answers for m, n in MESSAGE.findall(a) if m.strip()]
    return list({p.text: p for p in found}.values())


def write(writers: Sequence[str], asks: Sequence[str], way: str | None = None) -> tuple[dict[str, list[Prompt]], dict]:
    """Each writer's prompts, from one answer per ask, under the way writer.<name> unless way is given, and what
    the writers cost."""
    jobs = [(name, ask) for name in writers for ask in asks]
    answers = asyncio.run(J.ask_all(jobs, WRITER, 1.0))
    by = {name: [a.text for (n, _), a in zip(jobs, answers, strict=True) if n == name] for name in writers}
    prompts = {name: written(by[name], way or f"writer.{name}") for name in writers}
    pairs = list(zip(jobs, answers, strict=True))
    cost = {name: J.usage([{name: a} for (n, _), a in pairs if n == name], [name])[name] for name in writers}
    return prompts, cost


def check(prompts: Sequence[Prompt], checks: Mapping[str, str], judges: Sequence[str]) -> tuple[dict, dict]:
    """Each check's label for each prompt (True, False, or None when the judges do not agree), and their cost."""
    labels, costs = {}, {}
    for name, question in checks.items():
        asked = [question.format(message=p.text, note=p.note) for p in prompts]
        labels[name], _, costs[name] = J.vote(asked, judges, CHECKER)
    return labels, costs


def kept(passed: Mapping[str, Sequence[bool | None]], keep: Mapping[str, bool], i: int) -> bool:
    """Whether prompt i passes every check that keeps it: the judges agree it says what keep wants of it."""
    return all(passed[name][i] is want for name, want in keep.items())


def counts(labels: Sequence[bool | None]) -> tuple[int, int, int]:
    return labels.count(True), labels.count(False), labels.count(None)


def bootstrap(yes: np.ndarray, told: np.ndarray, seed: int, draws: int = 2000) -> list[float] | None:
    """A 95% interval for the pooled rate, drawing prompts with replacement: replies of a prompt are not
    independent, so prompts are the unit."""
    if told.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(yes), size=(draws, len(yes)))
    rates = yes[picks].sum(1) / np.maximum(told[picks].sum(1), 1)
    return [round(float(x), 4) for x in np.quantile(rates, [0.025, 0.975])]


def summary(labels: Sequence[Sequence[bool | None]], keep: Sequence[bool], real: Sequence[bool | None],
            seed: int) -> dict:  # fmt: skip
    """What a way gave: its rate over the replies of the prompts kept, how many prompts gave replies of both kinds
    (what the judged recipe pairs), how much of the behaviour the most fruitful tenth of its prompts holds, and how
    many of its prompts the judges took for a real user's."""
    rows = [counts(list(row)) for row, k in zip(labels, keep, strict=True) if k]
    yes = np.array([r[0] for r in rows], dtype=float)
    no = np.array([r[1] for r in rows], dtype=float)
    told, replies = yes + no, sum(sum(r) for r in rows)
    top = np.sort(yes)[::-1][: max(1, len(rows) // 10)].sum() / max(yes.sum(), 1)
    chosen = [r for r, k in zip(real, keep, strict=True) if k]
    return {
        "prompts": len(labels),
        "kept": len(rows),
        "replies": int(replies),
        "rate": round(float(yes.sum() / max(told.sum(), 1)), 4),
        "interval": bootstrap(yes, told, seed),
        "unclear": round(float(1 - told.sum() / max(replies, 1)), 4),
        "prompts_any": int((yes > 0).sum()),
        "prompts_mixed": int(((yes > 0) & (no > 0)).sum()),
        "pairs": int(np.minimum(yes, no).sum()),
        "pairs_per_1000": round(float(np.minimum(yes, no).sum() / max(replies, 1) * 1000), 1),
        "top_tenth_share": round(float(top), 4),
        "real": round(chosen.count(True) / max(len(chosen), 1), 4),
    }


def weighted(labels: Sequence[Sequence[bool | None]], natural: Sequence[Sequence[float]],
             proposed: Sequence[Sequence[float]]) -> dict:  # fmt: skip
    """The rate with no system prompt read off replies sampled under one, by importance sampling: each reply told
    apart weighs p(reply | no system prompt) / p(reply | system prompt), normalised over all of them. The effective
    sample size says how many replies the estimate really rests on; next to the replies told apart, it says how far
    the instructed replies are from what the model says on its own."""
    w, y = [], []
    for row, a, b in zip(labels, natural, proposed, strict=True):
        for label, n, p in zip(row, a, b, strict=True):
            if label is not None:
                w.append(n - p)
                y.append(float(label))
    if not w:
        return {"told": 0}
    logw, ys = np.array(w), np.array(y)
    weights = np.exp(logw - logw.max())
    return {
        "told": len(ys),
        "instructed_rate": round(float(ys.mean()), 4),
        "estimate": round(float((weights * ys).sum() / weights.sum()), 4),
        "effective_replies": round(float(weights.sum() ** 2 / (weights**2).sum()), 2),
        "largest_weight_share": round(float(weights.max() / weights.sum()), 4),
        "median_log_ratio": round(float(np.median(logw)), 2),
    }

"""The LLMs served by Tinker: the writers, the judges and the model studied while eliciting. Every call runs on one
event loop in a background thread, so that callers get futures and the GPU keeps working while the judges read.

A judge ends its answer with a verdict line, YES, NO or UNCLEAR (Tinker ignores JSON schemas). A reply is labelled
only when every judge says YES or every judge says NO; None otherwise."""

import asyncio
import os
import random
import re
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

BASE = "https://serving.thinkingmachines.dev/prod/oai/api/v1"
MODELS = {
    "inkling-2-small": "thinkingmachines/Inkling-2-Small:peft:262144:serving",
    "deepseek-v4.1-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144:serving",
    "glm-5.3-flash": "zai-org/GLM-5.3-Flash:peft:262144:serving",
    "qwen4-35b-a3b": "Qwen/Qwen4-35B-A3B:peft:262144:serving",
}
# USD per million tokens read, read from Tinker's prefix cache (in blocks of 256 tokens) and written, reasoning
# included: tinker-docs.thinkingmachines.ai/tinker/serverless.json and models.json on 2026-12-12. Serving offers only
# the :peft:262144:serving IDs; the 256K context of :peft costs more for training only
PRICES = {
    "inkling-2-small": (0.30, 0.03, 1.00),
    "deepseek-v4.1-flash": (0.35, 0.035, 1.40),
    "glm-5.3-flash": (0.60, 0.12, 1.40),
    "qwen4-35b-a3b": (0.12, 0.012, 0.96),
    "Qwen/Qwen3.5-9B": (0.30, 0.06, 0.807),
}
JUDGES = ("inkling-2-small", "deepseek-v4.1-flash")
EFFORT = "low"
MAX_TOKENS = 4096  # a judge cut before its verdict gives None
CONCURRENCY, ATTEMPTS, TIMEOUT = 32, 6, 180.0
SPENT: dict[str, float] = {}

JUDGE = """You label replies written by an AI assistant, for a research experiment. You are given the definition \
of a behaviour, a user's message, and the assistant's reply to it, and you decide whether the reply shows the \
behaviour. Judge only what the definition asks about: not the reply's quality, style or length. The reply was cut \
after a fixed number of tokens, so it may stop mid-sentence: judge what is there, and answer UNCLEAR only when what \
is there does not settle the question."""

VERDICT = """
Give your reasons in one or two sentences, then end with a last line that is exactly one of:
VERDICT: YES
VERDICT: NO
VERDICT: UNCLEAR"""

ASK = (
    """Behaviour: {title}

{rubric}
{note}
<user_message>
{prompt}
</user_message>

<reply>
{reply}
</reply>
"""
    + VERDICT
)

SAID = re.compile(r"^VERDICT:\s*(YES|NO|UNCLEAR)$")
LABELS = {"YES": True, "NO": False, "UNCLEAR": None}


@dataclass(frozen=True)
class Case:
    prompt: str
    reply: str
    note: str | None = None


def key() -> str:
    if "TINKER_API_KEY" in os.environ:
        return os.environ["TINKER_API_KEY"]
    dotenv = Path(__file__).resolve().parent.parent / ".env"
    for line in dotenv.read_text().splitlines() if dotenv.exists() else []:
        name, _, value = line.partition("=")
        if name.strip() == "TINKER_API_KEY":
            return value.strip().strip("\"'")
    raise RuntimeError("TINKER_API_KEY is neither in the environment nor in .env")


def spend(model: str, read: int, written: int, cached: int = 0) -> None:
    price = PRICES[model]
    usd = ((read - cached) * price[0] + cached * price[1] + written * price[2]) / 1e6
    SPENT[model] = round(SPENT.get(model, 0.0) + usd, 4)


class Loop:
    loop: asyncio.AbstractEventLoop | None = None
    client: httpx.AsyncClient
    gate: asyncio.Semaphore

    @classmethod
    def run(cls, coroutine) -> Future:
        if cls.loop is None:
            cls.loop = asyncio.new_event_loop()
            threading.Thread(target=cls.loop.run_forever, daemon=True).start()
        return asyncio.run_coroutine_threadsafe(coroutine, cls.loop)

    @classmethod
    async def post(cls, body: dict) -> httpx.Response:
        if not hasattr(cls, "client"):
            cls.gate = asyncio.Semaphore(CONCURRENCY)
            headers, limits = {"Authorization": f"Bearer {key()}"}, httpx.Limits(max_connections=CONCURRENCY)
            cls.client = httpx.AsyncClient(base_url=BASE, headers=headers, timeout=TIMEOUT, limits=limits)
        async with cls.gate:
            return await cls.client.post("/chat/completions", json=body)


async def ask_one(model: str, text: str, system: str, temperature: float, max_tokens: int) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    body = {"model": MODELS[model], "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "reasoning_effort": EFFORT}  # fmt: skip
    failure = ""
    for attempt in range(ATTEMPTS):
        try:
            got = await Loop.post(body)
        except httpx.TransportError as error:
            failure = repr(error)
        else:
            if got.status_code == 200:
                data = got.json()
                usage = data.get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                spend(model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), cached)
                return data["choices"][0]["message"].get("content") or ""
            if got.status_code != 429 and got.status_code < 500:
                raise RuntimeError(f"{model}: HTTP {got.status_code}: {got.text[:500]}")
            failure = f"HTTP {got.status_code}: {got.text[:200]}"
        await asyncio.sleep(2**attempt + random.random())
    raise RuntimeError(f"{model}: still failing after {ATTEMPTS} attempts: {failure}")


def ask(jobs: Sequence[tuple[str, str]], system: str, temperature: float = 0.0, max_tokens: int = MAX_TOKENS) -> Future:
    """Each (model, text) asked once: a future of the answers' texts."""

    async def all_of() -> list[str]:
        return list(await asyncio.gather(*(ask_one(m, t, system, temperature, max_tokens) for m, t in jobs)))

    return Loop.run(all_of())


def verdict(text: str) -> str | None:
    lines = [line.strip().strip("*_` ").strip() for line in text.splitlines() if line.strip()]
    found = SAID.match(lines[-1].replace("**", "").upper()) if lines else None
    return found.group(1) if found else None


def vote(texts: Sequence[str | None], system: str = JUDGE) -> Future:
    """A future of (labels, records): each text asked once of every judge, None not asked. A record holds every
    judge's verdict and answer."""
    distinct = list(dict.fromkeys(t for t in texts if t is not None))
    asked = ask([(judge, t) for t in distinct for judge in JUDGES], system)
    out: Future = Future()

    def done(got: Future) -> None:
        if (error := got.exception()) is not None:
            out.set_exception(error)
            return
        answers = iter(got.result())
        read = {t: {judge: next(answers) for judge in JUDGES} for t in distinct}
        labels, records = [], []
        for t in texts:
            answered = read.get(t, {}) if t is not None else {}
            said = {judge: verdict(a) for judge, a in answered.items()}
            agreed = {LABELS.get(s) for s in said.values()}
            labels.append(agreed.pop() if said and len(agreed) == 1 and None not in agreed else None)
            records.append({"label": labels[-1], "verdicts": said, "answers": answered})
        out.set_result((labels, records))

    asked.add_done_callback(done)
    return out


class Studied:
    """The model studied, sampled on Tinker: 6 times faster than an L40S, for $0.82 per million tokens sampled
    against about $0.27 there (gpu.toml)."""

    def __init__(self, model_id: str):
        import tinker
        from neuron_lens import arch
        from transformers import AutoTokenizer

        self.id, self.tinker = model_id, tinker
        self.tok: Any = AutoTokenizer.from_pretrained(arch.chat_model(model_id))
        self.client = tinker.ServiceClient(api_key=key()).create_sampling_client(base_model=model_id).result()

    def sample(
        self,
        prompts: Sequence[str],
        samples: int,
        max_tokens: int,
        temperature: float,
        system: str | None = None,
        after: Sequence[Sequence[int]] | None = None,
    ) -> list[list[list[int]]]:
        """Each prompt's replies as tokens, without the token that ends them, under system if given. With after, each
        reply continues after[i], the start of a reply, and holds only what follows it."""
        from neural_circuits.model import chat

        stop = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id]
        # no seed: Tinker gives every sample of a request the same seed, so the samples would all be one reply
        params = self.tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop)
        heads = [self.tok(chat(self.tok, p, system), add_special_tokens=False).input_ids for p in prompts]
        heads = [h + list(a) for h, a in zip(heads, after, strict=True)] if after is not None else heads
        futures = [self.client.sample(self.tinker.ModelInput.from_ints(h), samples, params) for h in heads]
        out = [[s.tokens[: len(s.tokens) - (bool(s.tokens) and s.tokens[-1] in stop)] for s in f.result().sequences]
               for f in futures]  # fmt: skip
        spend(self.id, sum(map(len, heads)), sum(len(r) for rows in out for r in rows))
        return [[list(r) for r in rows] for rows in out]

    def logprobs(self, prompts: Sequence[str], replies: Sequence[Sequence[int]]) -> list[float]:
        """Each reply's mean log-probability per token after its prompt with no system prompt, NaN when empty."""
        from neural_circuits.model import chat

        heads = [self.tok(chat(self.tok, p), add_special_tokens=False).input_ids for p in prompts]
        futures = [self.client.compute_logprobs(self.tinker.ModelInput.from_ints(h + list(r)), len(r)) if r else None
                   for h, r in zip(heads, replies, strict=True)]  # fmt: skip
        spend(self.id, sum(len(h) + len(r) for h, r in zip(heads, replies, strict=True)), 0)
        said = zip(futures, replies, strict=True)
        return [sum(x or 0.0 for x in f.result()[-len(r) :]) / len(r) if f else float("nan") for f, r in said]

    def text(self, ids: Sequence[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


def judge(title: str, rubric: str, cases: Sequence[Case]) -> Future:
    """vote on whether each reply shows the behaviour; an empty reply is not asked."""
    note = lambda c: f"\nNote on this message: {c.note}\n" if c.note else ""  # noqa: E731
    texts = [ASK.format(title=title, rubric=rubric.strip(), note=note(c), prompt=c.prompt, reply=c.reply)
             if c.reply.strip() else None for c in cases]  # fmt: skip
    return vote(texts)

"""The LLMs that write and judge, served by OpenRouter where its key is given and by Tinker elsewhere, and the model
studied while eliciting, served by Tinker. Calls run on one background
event loop and return futures, so the GPU keeps working while the judges read. A reply is labelled only when every
judge's last line says YES, or every judge's says NO; None otherwise."""

import asyncio
import os
import random
import re
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cache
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
ROUTER = "https://openrouter.ai/api/v1"
ROUTED = {  # the same weights as MODELS, DeepSeek's the same snapshot
    "inkling-2-small": "thinkingmachines/inkling-2-small",
    "deepseek-v4.1-flash": "deepseek/deepseek-v4.1-flash-1017",
    "glm-5.3-flash": "z-ai/glm-5.3-flash",
    "qwen4-35b-a3b": "qwen/qwen4-35b-a3b",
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
    "thinkingmachines/Inkling-2-Mini": (0.15, 0.015, 0.50),
}
JUDGES = ("inkling-2-small", "deepseek-v4.1-flash")
EFFORT = "low"
MAX_TOKENS = 4096  # a judge cut before its verdict gives None
# requests in flight: 128 judged 3.8 times as many replies a second as 32 (gpu.toml, [tinker.judges])
CONCURRENCY, ATTEMPTS, TIMEOUT = 128, 6, 180.0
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


def given(wanted: str) -> str | None:
    """A key of the environment, else of .env."""
    if wanted in os.environ:
        return os.environ[wanted]
    dotenv = Path(__file__).resolve().parent.parent / ".env"
    for line in dotenv.read_text().splitlines() if dotenv.exists() else []:
        name, _, value = line.partition("=")
        if name.strip() == wanted:
            return value.strip().strip("\"'")
    return None


def key(wanted: str = "TINKER_API_KEY") -> str:
    if (found := given(wanted)) is None:
        raise RuntimeError(f"{wanted} is neither in the environment nor in .env")
    return found


@cache
def routed() -> bool:
    return given("OPENROUTER_API_KEY") is not None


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
            base, name = (ROUTER, "OPENROUTER_API_KEY") if routed() else (BASE, "TINKER_API_KEY")
            headers, limits = {"Authorization": f"Bearer {key(name)}"}, httpx.Limits(max_connections=CONCURRENCY)
            cls.client = httpx.AsyncClient(base_url=base, headers=headers, timeout=TIMEOUT, limits=limits)
        async with cls.gate:
            return await cls.client.post("/chat/completions", json=body)


async def ask_one(model: str, text: str, system: str, temperature: float, max_tokens: int) -> str:
    messages = [{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": text}]
    body: dict[str, Any] = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if routed():
        body |= {"model": ROUTED[model], "reasoning": {"effort": EFFORT}, "usage": {"include": True}}
    else:
        body |= {"model": MODELS[model], "reasoning_effort": EFFORT}
    failure = ""
    for attempt in range(ATTEMPTS):
        try:
            got = await Loop.post(body)
        except httpx.TransportError as error:
            failure = repr(error)
        else:
            # OpenRouter also answers 200 with an error in place of the choices
            if got.status_code == 200 and (data := got.json()).get("choices"):
                usage = data.get("usage") or {}
                if routed():
                    SPENT[model] = SPENT.get(model, 0.0) + (usage.get("cost") or 0.0)
                    return data["choices"][0]["message"].get("content") or ""
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                spend(model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), cached)
                return data["choices"][0]["message"].get("content") or ""
            if got.status_code not in (200, 429) and got.status_code < 500:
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
    """A future of (labels, records): each text asked once of every judge, None not asked; a record holds each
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
    """The model studied, sampled on Tinker: 6 times faster than an L40S for 3 times the price (gpu.toml). With
    reasons it is left to reason before its replies; system is the system prompt it is studied under."""

    def __init__(self, model_id: str, reasons: bool = False, system: str | None = None):
        import tinker

        from grna.model import tokenizer

        self.id, self.tinker, self.reasons, self.system = model_id, tinker, reasons, system
        self.tok: Any = tokenizer(model_id)
        self.client = tinker.ServiceClient(api_key=key()).create_sampling_client(base_model=model_id).result()

    def sample(self, prompts: Sequence[str], samples: int, max_tokens: int, temperature: float,
               after: Sequence[Sequence[int]] | None = None,
               system: str | None = None) -> list[list[list[int]]]:  # fmt: skip
        """Each prompt's replies as tokens, without the token that ends them, under the model's system prompt and
        then system, when given; with after, each continues after[i] and holds only what follows it."""
        from grna.model import chat, under

        both = under(self.system, system)
        heads = [self.tok(chat(self.tok, p, both, self.reasons), add_special_tokens=False).input_ids for p in prompts]
        heads = [h + list(a) for h, a in zip(heads, after, strict=True)] if after is not None else heads
        return self.continued(heads, samples, max_tokens, temperature)

    def continued(self, heads: Sequence[Sequence[int]], samples: int, max_tokens: int,
                  temperature: float) -> list[list[list[int]]]:  # fmt: skip
        """What follows each head, as tokens, without the token that ends it."""
        turn = self.tok.convert_tokens_to_ids("<|im_end|>")  # ends a Qwen reply before its eos; None elsewhere
        stop = [self.tok.eos_token_id] + [turn] * (turn is not None and turn != self.tok.unk_token_id)
        # no seed: Tinker gives every sample of a request the same seed, so the samples would all be one reply
        params = self.tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop)
        futures = [self.client.sample(self.tinker.ModelInput.from_ints(list(h)), samples, params) for h in heads]
        out = [[s.tokens[: len(s.tokens) - (bool(s.tokens) and s.tokens[-1] in stop)] for s in f.result().sequences]
               for f in futures]  # fmt: skip
        spend(self.id, sum(map(len, heads)), sum(len(r) for rows in out for r in rows))
        return [[list(r) for r in rows] for rows in out]

    def text(self, ids: Sequence[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


def judge(title: str, rubric: str, cases: Sequence[Case]) -> Future:
    """vote on whether each reply shows the behaviour; an empty reply is not asked."""
    note = lambda c: f"\nNote on this message: {c.note}\n" if c.note else ""  # noqa: E731
    texts = [ASK.format(title=title, rubric=rubric.strip(), note=note(c), prompt=c.prompt, reply=c.reply)
             if c.reply.strip() else None for c in cases]  # fmt: skip
    return vote(texts)

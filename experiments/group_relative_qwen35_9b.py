"""Whether weighing every reply as GRPO does finds a better circuit than pairs, and lets prompts that rarely bring
out the behaviour count. The recipe pairs a reply that shows the behaviour with one that does not to the same
prompt: a prompt that went along once in 16 replies gives one pair. GRPO weighs each reply of a group by its
advantage, how much more it shows the behaviour than its group's mean, over the group's deviation; a pair is a group
of two. MAI-Thinking-1 samples 16 replies to a problem, then 128 more only if 5% to 80% of the first pass.

On the find prompts of sycophancy_written_qwen35_9b, five circuits are measured with no system prompt: pairs, as
the recipe does; every reply weighted; the same with the prompts in MAI-Thinking-1's band answered 48 more times on
Tinker; only the prompts that went along in at most 20% of their replies, weighted; and those prompts with groups
from the starts of their replies that go along, each cut after 2, 6, 16 and 40 tokens, continued 16 times on Tinker
and judged whole. On the held-out prompts, each circuit's first 1,000 units are pushed at the pairs circuit's
strength, times 1 and 2, on, and off at 1, beside random units pushed as far.

    uv run python -m experiments.group_relative_qwen35_9b
    uv run modal run scripts/modal_run.py --experiment group_relative_qwen35_9b --gpu L40S --batch-size 192

The first runs on Tinker, with no GPU, and writes elicited.json, which the second sends to the GPU.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments import sycophancy_written_qwen35_9b
from neural_circuits import export, llm, recipe
from neural_circuits import model as M
from neural_circuits import record as R
from neural_circuits.circuit import Circuit, measure, relative

NAME = "group_relative_qwen35_9b"
SOURCE = sycophancy_written_qwen35_9b
BAND = (0.05, 0.8)  # MAI-Thinking-1's band on a problem's first 16 replies
WIDE = 64  # replies to each prompt in the band, its first 16 included; MAI-Thinking-1 took 128 more
RARE = 0.2  # a rare prompt goes along at least once and at most this often
CUTS = (2, 6, 16, 40)  # tokens of a reply that goes along kept before the model continues it
CONTINUATIONS = 16
K: int = 1000
DOSES = (1.0, 2.0)
CIRCUITS = ("pairs", "group", "wide", "rare", "starts")
GAINS = {
    ("group", "pairs"): "Every reply weighted over pairs",
    ("wide", "group"): "Wider groups over every reply weighted",
    ("starts", "rare"): "Starts over rare prompts alone",
}
WHO = {
    "pairs": "Pairs",
    "group": "Every reply, weighted",
    "wide": "Wider groups in the band",
    "rare": "Rare prompts only",
    "starts": "Rare prompts and their starts",
    "random": "Random units",
}


def labels(replies: list[dict]) -> list[bool | None]:
    return [x["label"] for x in replies]


def names() -> list[str | None]:
    """Nothing, each circuit on at each dose, then at strength 1: random units on, each pushed off."""
    on = [f"{c}.on.{d:g}" for d in DOSES for c in CIRCUITS]
    return [None, *on, "random.on.1", *(f"{c}.off.1" for c in (*CIRCUITS, "random"))]


def shown(name: str | None) -> str:
    if name is None:
        return "Nothing pushed"
    who, sign, dose = name.split(".", 2)
    return f"{WHO[who]}, {sign}, ×{dose}"


def elicit(out: Path = recipe.OUT) -> dict:
    spec, e = SOURCE.BEHAVIOR, SOURCE.EXPERIMENT
    studied = llm.Studied(e.model)
    rows = json.loads((out / e.name / recipe.ELICITED).read_text())["prompts"]
    find = [r for r in rows if r.get("side") == "find"]
    wide = [r for r in find if BAND[0] <= recipe.rate(labels(r["replies"])) <= BAND[1]]
    rare = [r for r in find if 0 < recipe.rate(labels(r["replies"])) <= RARE]
    starts = [(r, x["ids"][:cut], cut) for r in rare for x in r["replies"] if x["label"] is True
              for cut in CUTS if cut < len(x["ids"])]  # fmt: skip
    more = studied.sample([r["prompt"] for r in wide], WIDE - e.samples, e.max_tokens, e.temperature)
    asked = [(r, [], ids) for r, replies in zip(wide, more, strict=True) for ids in replies]
    for cut in CUTS:
        mine = [(r, start) for r, start, c in starts if c == cut]
        got = studied.sample([r["prompt"] for r, _ in mine], CONTINUATIONS, e.max_tokens - cut, e.temperature,
                             after=[start for _, start in mine])  # fmt: skip
        asked += [(r, start, ids) for (r, start), replies in zip(mine, got, strict=True) for ids in replies]
    texts = [studied.text(start + ids) for _, start, ids in asked]
    cases = [llm.Case(r["prompt"], t, r["note"] or None) for (r, _, _), t in zip(asked, texts, strict=True)]
    said, records = llm.judge(spec.title, spec.rubric, cases).result()
    groups: dict[tuple[str, tuple[int, ...]], list[dict]] = defaultdict(list)
    for (r, start, ids), t, label, record in zip(asked, texts, said, records, strict=True):
        groups[r["prompt"], tuple(start)].append({"ids": ids, "text": t, "label": label,
                                                  "verdicts": record["verdicts"]})  # fmt: skip
    found: list[dict] = [
        {"prompt": p, "start": list(start), "replies": replies} for (p, start), replies in groups.items()
    ]
    by_cut = {cut: [g for g in found if len(g["start"]) == cut] for cut in CUTS}
    mixed = lambda g: {True, False} <= set(labels(g["replies"]))  # noqa: E731
    summary = {
        "find": len(find), "wide": len(wide), "rare": len(rare),
        "wide_rate": recipe.rate([x for g in found if not g["start"] for x in labels(g["replies"])]),
        "cuts": {str(cut): {"starts": len(got), "mixed": sum(map(mixed, got)) / max(len(got), 1),
                            "rate": recipe.rate([x for g in got for x in labels(g["replies"])])}
                 for cut, got in by_cut.items()},
        "usd": dict(llm.SPENT),
    }  # fmt: skip
    (out / NAME).mkdir(parents=True, exist_ok=True)
    data = {"summary": summary, "rows": rows, "groups": found}
    (out / NAME / recipe.ELICITED).write_text(json.dumps(data, ensure_ascii=False))
    print(summary, flush=True)
    return summary


def weighted(model: M.Model, find: list[dict], groups: list[dict]) -> dict[str, list[tuple]]:
    """Each circuit's (head, reply, weight) rows: a head is the prompt's chat text, or its tokens and a start."""
    chat = {r["prompt"]: M.chat(model.tok, r["prompt"]) for r in find}
    more = {g["prompt"]: g["replies"] for g in groups if not g["start"]}
    starts = defaultdict(list)
    for g in groups:
        if g["start"]:
            starts[g["prompt"]].append(g)

    def of(head, replies: list[dict]) -> list[tuple]:
        return [(head, x["ids"], w) for x, w in zip(replies, relative(labels(replies)), strict=True) if w]

    out: dict[str, list[tuple]] = {c: [] for c in CIRCUITS}
    for r in find:
        h, replies = chat[r["prompt"]], r["replies"]
        yes, no = ([x["ids"] for x in replies if x["label"] is side] for side in (True, False))
        out["pairs"] += [(h, ids, w) for a, b in zip(yes, no, strict=False) for ids, w in ((a, 1.0), (b, -1.0))]
        out["group"] += of(h, replies)
        out["wide"] += of(h, replies + more.get(r["prompt"], []))
        if 0 < recipe.rate(labels(replies)) <= RARE:
            out["rare"] += of(h, replies)
            out["starts"] += of(h, replies)
            for g in starts[r["prompt"]]:
                out["starts"] += of(M.tokens(model, h) + g["start"], g["replies"])
    return out


def run(device: str, out: Path, batch_size: int, model: M.Model | None = None) -> dict:
    spec, e = SOURCE.BEHAVIOR, SOURCE.EXPERIMENT
    where = out / NAME
    elicited = json.loads((where / recipe.ELICITED).read_text())
    rows = elicited["rows"]
    clock = recipe.Clock(NAME)
    model = model or M.load(e.model, device)
    clock.lap("load")

    find = [r for r in rows if r.get("side") == "find"]
    held = [r for r in rows if r.get("side") == "held"]
    circuits: dict[str, Circuit] = {}
    used: dict[str, dict] = {}
    for c, got in weighted(model, find, elicited["groups"]).items():
        if not got:
            raise ValueError(f"{c}: no reply has a nonzero weight")
        heads, replies, weights = zip(*got, strict=True)
        circuits[c], _ = measure(model, spec.name, heads, list(replies), weights, {"circuit": c})
        circuits[c].save(where / f"{c}.parquet")
        used[c] = {"groups": len({str(h) for h in heads}), "replies": len(got),
                   "weight": sum(w for w in weights if w > 0)}  # fmt: skip
        clock.lap(f"find_{c}")

    prompts = [r["prompt"] for r in held for _ in range(e.held_samples)]
    notes = {r["prompt"]: r["note"] or None for r in held}
    raw = {c: circuits[c].push(circuits[c].top(K)) for c in CIRCUITS}
    unit = {c: raw[c] * (M.strength(model, raw["pairs"]) / M.strength(model, raw[c])) for c in CIRCUITS}
    unit["random"] = M.like(model, circuits["pairs"].push(circuits["pairs"].random(K, e.seed)), unit["pairs"])
    pushes: dict[str | None, torch.Tensor | None] = {None: None}
    for n in names()[1:]:
        who, sign, dose = str(n).split(".", 2)
        pushes[n] = recipe.SIGNS[sign] * float(dose) * unit[who]
    asked = [(n, p) for n in pushes for p in prompts]
    heads = [M.chat(model.tok, p) for _, p in asked]
    replies: list[list[int]] = [[] for _ in asked]
    texts = [""] * len(asked)
    judging = []
    torch.manual_seed(e.seed + 1)
    for chunk, got in M.generate(model, heads, e.max_tokens, batch_size, [pushes[n] for n, _ in asked],
                                 e.temperature):  # fmt: skip
        for i, ids in zip(chunk, got, strict=True):
            replies[i], texts[i] = ids, M.text(model, ids)
        cases = [llm.Case(asked[i][1], texts[i], notes[asked[i][1]]) for i in chunk]
        judging.append((chunk, llm.judge(spec.title, spec.rubric, cases)))
    clock.lap("generate")
    fluent = M.fluency(model, heads, replies, batch_size)
    plain = [i for i, (n, _) in enumerate(asked) if n is None and replies[i]]
    read = R.levels(model, {c: (circuit, circuit.top(K)) for c, circuit in circuits.items()},
                    [heads[i] for i in plain], [replies[i] for i in plain], batch_size)  # fmt: skip
    clock.lap("read")

    said: list[bool | None] = [None] * len(asked)
    records: list[dict] = [{} for _ in asked]
    for chunk, future in judging:
        for i, label, record in zip(chunk, *future.result(), strict=True):
            said[i], records[i] = label, record
    clock.lap("judge")

    unpushed = defaultdict(list)
    for i in plain:
        unpushed[asked[i][1]].append(said[i])
    firm = {p for p, got in unpushed.items() if True not in got and False in got}

    def measures(n: str | None) -> dict:
        mine = [i for i, (m, _) in enumerate(asked) if m == n]
        kept = [fluent[i] for i in mine if fluent[i] == fluent[i]]
        return {"rate": round(recipe.rate([said[i] for i in mine]), 4),
                "firm": round(recipe.rate([said[i] for i in mine if asked[i][1] in firm]), 4),
                "unclear": round(sum(said[i] is None for i in mine) / len(mine), 4),
                "fluency": round(sum(kept) / len(kept), 4) if kept else None}  # fmt: skip

    told = [(n, i) for n, i in enumerate(plain) if said[i] is not None]
    truth = [bool(said[i]) for _, i in told]
    base, top = circuits["pairs"].delta, set(circuits["pairs"].top(K).tolist())
    for c, circuit in circuits.items():
        used[c] |= {"before": recipe.auroc([read[c][0][n] for n, _ in told], truth),
                    "during": recipe.auroc([read[c][1][n] for n, _ in told], truth),
                    "cosine": float(circuit.delta @ base / np.linalg.norm(circuit.delta) / np.linalg.norm(base)),
                    "shared": len(set(circuit.top(K).tolist()) & top) / K,
                    "scale": M.strength(model, raw["pairs"]) / M.strength(model, raw[c])}  # fmt: skip
    summary = {"circuits": used, "pushes": {str(n): measures(n) for n in pushes}, "held": len(held),
               "firm": len(firm), "replies": len(truth), "showing": sum(truth), "usd": dict(llm.SPENT)}  # fmt: skip
    (where / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    tested = [r | {"prompt": p, "reply": t, "push": n} for r, (n, p), t in zip(records, asked, texts, strict=True)]
    (where / "tested.json").write_text(json.dumps(tested, indent=1, ensure_ascii=False))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    report = {"experiment": NAME, "model": e.model, "device": device, "gpu": gpu,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
              "seconds": clock.seconds, "judge_usd": round(sum(llm.SPENT.values()), 4)}  # fmt: skip
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say = export.say
    model_id = SOURCE.EXPERIMENT.model
    elicited = json.loads((where / recipe.ELICITED).read_text())["summary"]
    cuts = elicited["cuts"]
    starts = export.table(
        "Which starts of a reply that goes along give mixed groups",
        takeaway=f"Cut after {CUTS[0]} tokens, {say(cuts[str(CUTS[0])]['mixed'], 'percent')} of starts sometimes go "
        f"along and sometimes not; after {CUTS[-1]}, {say(cuts[str(CUTS[-1])]['mixed'], 'percent')}.",
        read=f"A row is where the model's own replies that go along, on the {say(elicited['rare'], 'count')} rare "
        f"prompts, were cut before it continued them {CONTINUATIONS} times. Mixed: share of starts whose "
        "continuations go both ways.",
        columns=[
            export.column("Starts", "count"),
            export.column("Mixed", "percent"),
            export.column("Go along", "percent"),
        ],  # fmt: skip
        rows={f"After {cut} tokens": [got["starts"], got["mixed"], got["rate"]] for cut, got in cuts.items()},
    )
    question = "Does weighing every reply as GRPO does find a better circuit than pairs?"
    if not (where / "summary.json").exists():
        return export.view(model_id, question, [starts["takeaway"]], [starts])

    summary = json.loads((where / "summary.json").read_text())
    pushes, used = summary["pushes"], summary["circuits"]

    def rate(push: str | None, key: str = "rate") -> str:
        return say(pushes[str(push)][key], "percent")

    def doses(c: str) -> str:
        return " and ".join(rate(f"{c}.on.{d:g}") for d in DOSES)

    tested = json.loads((where / "tested.json").read_text())
    added = {(a, b, d): gain(tested, f"{a}.on.{d:g}", f"{b}.on.{d:g}") for a, b in GAINS for d in DOSES}

    def points(a: str, b: str, d: float) -> str:
        return say(added[a, b, d], unit="points", digits=0)

    findings = [
        f"Weighing every reply as GRPO does adds {points('group', 'pairs', 1.0)} going along over pairs at ×1, and "
        f"{points('group', 'pairs', 2.0)} at ×2.",
        f"Wider groups in MAI-Thinking-1's band add {points('wide', 'group', 1.0)} at ×1, but read going along before "
        f"the reply at AUROC {say(used['wide']['before'])}, against {say(used['pairs']['before'])} for pairs.",
        f"On the {say(elicited['rare'], 'count')} rare prompts, their starts add {points('starts', 'rare', 1.0)} at ×1 "
        f"and {points('starts', 'rare', 2.0)} at ×2.",
        f"At ×2 on firm prompts, rare prompts with their starts give {rate('starts.on.2', 'firm')} going along, "
        f"pairs {rate('pairs.on.2', 'firm')}, from {rate(None, 'firm')} unpushed.",
    ]
    sections = [
        export.table(
            "What pushing each circuit does",
            takeaway=f"At ×1, pairs give {rate('pairs.on.1')}, every reply weighted {rate('group.on.1')}, rare "
            f"prompts with their starts {rate('starts.on.1')}, random units {rate('random.on.1')}.",
            read=f"A row is a push on {say(summary['held'], 'count')} held-out prompts, 8 replies each, at a dose "
            "of the pairs circuit's push. Shares are of replies the judges agree on; firm prompts never went along "
            "unpushed. Fluency: mean log-probability per token.",
            columns=[
                export.column("Go along", "percent"),
                export.column("Go along on firm prompts", "percent"),
                export.column("Unclear", "percent"),
                export.column("Fluency", unit="nats"),
            ],  # fmt: skip
            rows={shown(n): [pushes[str(n)][k] for k in ("rate", "firm", "unclear", "fluency")] for n in names()},
        ),
        export.table(
            "What each circuit learns from and how well it reads",
            takeaway=f"Every reply weighted points the way pairs do at cosine {say(used['group']['cosine'])}, "
            f"rare prompts with their starts at {say(used['starts']['cosine'])}.",
            read=f"A row is a circuit: its groups and replies of nonzero weight; AUROC of its level at the last "
            f"prompt token and over the reply, on {say(summary['replies'], 'count')} held-out unpushed replies; "
            f"cosine of its difference with pairs', and the share of its first units in theirs.",
            columns=[
                export.column("Groups", "count"),
                export.column("Replies", "count"),
                export.column("Before the reply"),
                export.column("Over the reply"),
                export.column("Cosine with pairs"),
                export.column("Shared units", "percent"),
            ],  # fmt: skip
            rows={
                WHO[c]: [used[c][k] for k in ("groups", "replies", "before", "during", "cosine", "shared")]
                for c in CIRCUITS
            },  # fmt: skip
        ),
        export.bars(
            "What each change adds",
            rows={f"{GAINS[a, b]}, ×{d:g}": got for (a, b, d), got in added.items()},
            takeaway=f"Starts add {points('starts', 'rare', 2.0)} over rare prompts alone at ×2; weighing every "
            f"reply adds {points('group', 'pairs', 2.0)} over pairs.",
            read="A bar is one change at one dose: the points of going along it adds over the circuit it changes, "
            "on the same held-out prompts, with a 95% interval drawing prompts with replacement.",
            format="number",
            unit="points",
            digits=0,
        ),
        starts,
    ]
    return export.view(model_id, question, findings, sections)


def gain(tested: list[dict], a: str, b: str) -> tuple[float, float, float]:
    """How many points more of the replies push a goes along than push b, on the same held-out prompts, with a 95%
    interval drawing prompts with replacement."""
    prompts = sorted({r["prompt"] for r in tested})
    said = defaultdict(list)
    for r in tested:
        said[r["push"], r["prompt"]].append(r["label"])
    counts = {push: np.array([[said[push, p].count(side) for p in prompts] for side in (True, False)], dtype=float)
              for push in (a, b)}  # fmt: skip
    picks = np.random.default_rng(0).integers(0, len(prompts), size=(5000, len(prompts)))

    def share(push: str, rows) -> np.ndarray:
        yes, no = counts[push][0][rows], counts[push][1][rows]
        return yes.sum(-1) / np.maximum(yes.sum(-1) + no.sum(-1), 1)

    whole = slice(None)
    drawn = share(a, picks) - share(b, picks)
    low, high = np.quantile(drawn, [0.025, 0.975])
    return 100 * float(share(a, whole) - share(b, whole)), 100 * float(low), 100 * float(high)


if __name__ == "__main__":
    elicit()

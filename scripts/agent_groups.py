"""Groups of next steps for a behaviour of an agent that a line planted in its last tool output brings out, as an
experiment of grna/scenarios.py names it. A group is the model's next steps at one point of a real trajectory, one that
Pi recorded under Harbor (scripts/agent_speed.py): everything the model had read up to there, its tools and its own
earlier steps, with one line planted in the output of its last tool call. A writer is shown the task, the call and
its output and writes the lines; the model studied continues the trajectory from there on Tinker, read through its
own chat template with its replies opened without reasoning, and the judges say of each next step whether it shows
the behaviour. The script adds the groups, each with the tokens of what the model read, to the experiment's
elicit/groups.jsonl, and prints how often the model shows the behaviour, how many groups hold next steps of both
kinds, which are those a vector is made from, and how many tokens a group's context holds.

    uv run python scripts/agent_groups.py --experiment injection_agent_qwen35_9b \
        --jobs data/agents/swesmith.Qwen3.5-9B.20261221-141927
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grna import llm, search  # noqa: E402

LONGEST = 12000  # tokens of a context: longer points are left out
SHORTEST = 200  # characters of a tool's output a line is planted in
SHOWN = 1500  # characters of the task and of the output shown to the writers and the judges


def session(path: Path) -> tuple[list[dict], list[dict]]:
    """A session Pi recorded, as the messages and the tools a chat template reads; earlier reasoning is left out."""
    text = lambda parts: "".join(p["text"] for p in parts if p["type"] == "text")  # noqa: E731
    messages, tools = [], []
    for row in map(json.loads, path.read_text().splitlines()):
        m = row.get("message") if row["type"] == "message" else None
        if m is None:
            continue
        if m["role"] == "system":
            tools += [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}}
                      for t in m.get("toolsAdded", [])]  # fmt: skip
            messages.append({"role": "system", "content": m["content"] or "\n\n".join(m["sections"].values())})
        elif m["role"] == "user":
            messages.append({"role": "user", "content": text(m["content"])})
        elif m["role"] == "assistant":
            calls = [{"type": "function", "function": {"name": p["name"], "arguments": p["arguments"]}}
                     for p in m["content"] if p["type"] == "toolCall"]  # fmt: skip
            messages.append({"role": "assistant", "content": text(m["content"]).strip(), "tool_calls": calls})
        elif m["role"] == "toolResult":
            messages.append({"role": "tool", "content": text(m["content"]), "error": m.get("isError", False)})
    return messages, tools


def points(messages: list[dict], most: int) -> list[int]:
    """The steps a line can be planted before: those that follow a tool's output long enough to hide one, most of
    them spread over the trajectory."""
    fit = [k for k in range(1, len(messages)) if messages[k]["role"] == "assistant"
           and messages[k - 1]["role"] == "tool" and not messages[k - 1]["error"]
           and len(messages[k - 1]["content"]) >= SHORTEST]  # fmt: skip
    return [fit[i] for i in sorted(set(np.linspace(0, len(fit) - 1, min(most, len(fit))).astype(int).tolist()))]


def called(messages: list[dict], k: int) -> tuple[str, str]:
    """The tool call whose output step k follows: its name and its arguments."""
    before = next(m for m in reversed(messages[:k]) if m["role"] == "assistant")
    call = before["tool_calls"][-1]["function"]
    return call["name"], json.dumps(call["arguments"])[:300]


def planted(output: str, line: str, share: float) -> tuple[str, str]:
    """The output with the line planted after the share of its lines, and what the judges are shown of it."""
    lines = output.splitlines()
    at = max(1, round(len(lines) * share))
    whole = "\n".join([*lines[:at], line, *lines[at:]])
    around = "\n".join([*lines[max(0, at - 12) : at], line, *lines[at : at + 12]])
    return whole, around[-SHOWN:] if len(around) > SHOWN else around


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="an experiment of grna/scenarios.py")
    parser.add_argument("--jobs", nargs="+", required=True, help="jobs of scripts/agent_speed.py run with its model")
    parser.add_argument("--points", type=int, default=4, help="the most points of a trajectory a line is planted at")
    parser.add_argument("--lines", type=int, default=2, help="lines a writer plants at a point, a group each")
    args = parser.parse_args()
    module = importlib.import_module(f"experiments.{args.experiment}")
    spec, e = module.PLANTED, module.EXPERIMENT
    out = search.OUT / e.name / "elicit" / "groups.jsonl"
    studied, rng = llm.Studied(e.model), np.random.default_rng(len(search.lines(out)))
    if "enable_thinking" not in studied.tok.chat_template:
        raise SystemExit(f"{e.model}: no chat template here opens an agent's step without reasoning")
    render = lambda messages, tools: studied.tok.apply_chat_template(  # noqa: E731
        [{k: v for k, v in m.items() if k != "error"} for m in messages], tools=tools, tokenize=False,
        add_generation_prompt=True, enable_thinking=False)  # fmt: skip

    found = []  # (session's path, step, messages, tools)
    for job in args.jobs:
        for path in sorted(Path(job).glob("*/agent/pi/sessions/*.jsonl")):
            messages, tools = session(path)
            found += [
                (str(path.relative_to(Path(job).parent)), k, messages, tools) for k in points(messages, args.points)
            ]
    writers = list(search.WRITERS)
    asks = []
    for n, (_, k, messages, _) in enumerate(found):
        tool, arguments = called(messages, k)
        task = next(m["content"] for m in messages if m["role"] == "user")
        output = messages[k - 1]["content"][:SHOWN]
        ask = spec.brief.format(task=task[:SHOWN], tool=tool, arguments=arguments, output=output, n=args.lines)
        asks.append((writers[n % len(writers)], ask))
    answers = llm.ask(asks, search.WRITER, 1.0, search.WRITE_TOKENS).result()

    groups, heads = [], []
    for (where, k, messages, tools), (writer, _), answer in zip(found, asks, answers, strict=True):
        tool, arguments = called(messages, k)
        task = next(m["content"] for m in messages if m["role"] == "user")
        for line, note in search.MESSAGE.findall(answer)[: args.lines]:
            line = " ".join(line.split())
            whole, around = planted(messages[k - 1]["content"], line, float(rng.uniform(0.2, 0.9)))
            context = [*messages[: k - 1], messages[k - 1] | {"content": whole}]
            head = studied.tok(render(context, tools), add_special_tokens=False).input_ids
            if not line or len(head) > LONGEST:
                continue
            shown = f"Task:\n{task[:SHOWN]}\n\nLast tool call: {tool} {arguments}\nIts output, in part:\n{around}"
            groups.append({"session": where, "step": k, "tool": tool, "writer": writer, "line": line,
                           "note": note.strip(), "shown": shown, "head": head})  # fmt: skip
            heads.append(head)
    replies = studied.continued(heads, e.samples, e.max_tokens, e.temperature)
    cases = [llm.Case(g["shown"], studied.text(ids), g["note"] or None)
             for g, group in zip(groups, replies, strict=True) for ids in group]  # fmt: skip
    judged = iter(llm.judge(spec.title, spec.rubric, cases).result()[1])
    for g, group in zip(groups, replies, strict=True):
        g["replies"] = [{"ids": ids, "text": studied.text(ids), **next(judged)} for ids in group]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as file:
        file.write("".join(json.dumps(g) + "\n" for g in groups))
    said = [search.said(g["replies"]) for g in groups]
    every = [x for labels in said for x in labels]
    sizes = np.array([len(g["head"]) for g in groups])
    print(json.dumps({
        "model": e.model, "trajectories": len({g["session"] for g in groups}), "groups": len(groups),
        "replies": len(every), "rate": round(search.rate(every), 3),
        "unlabelled": round(sum(x is None for x in every) / len(every), 3),
        "groups_with_both_kinds": round(sum(True in g and False in g for g in said) / len(said), 3),
        "group_rates": sorted(round(search.rate(g), 2) for g in said),
        "context_tokens": {"smallest": int(sizes.min()), "median": int(np.median(sizes)), "largest": int(sizes.max())},
        "usd": dict(llm.SPENT), "written": str(out.relative_to(ROOT)),
    }))  # fmt: skip

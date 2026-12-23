"""Build and load the fixed benchmark workload.

Four request classes, chosen to differ in how much of the answer can be
copied from the prompt (which is what n-gram speculation feeds on):

    code_edit   HumanEval functions: add type hints and a docstring  (high overlap)
    doc_qa      SQuAD passages: answer and quote the supporting text  (medium)
    math        GSM8K: solve step by step                             (low, predictable)
    open_chat   Dolly: creative writing, brainstorming, open questions (low)

Build once on the laptop (`python -m specrouter.workloads build`) and ship
`data/workloads.jsonl` with every Kaggle run, so all runs use identical prompts.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import paths

CLASSES = ("code_edit", "doc_qa", "math", "open_chat")
DEFAULT_FILE = paths.DATA / "workloads.jsonl"
WARMUP_PER_CLASS = 10  # first N items of each class are reserved for warmup


@dataclass
class Request:
    id: str
    cls: str
    messages: list[dict]
    warmup: bool = False
    meta: dict = field(default_factory=dict)


SYSTEM = "You are a helpful assistant."


def _chat(user: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _code_edit(rows) -> list[Request]:
    out = []
    for r in rows:
        code = (r["prompt"] + r["canonical_solution"]).strip("\n")
        user = (
            "Add Python type hints and a short Google-style docstring to the function below. "
            "Do not change its behaviour. Return the complete updated code in one ```python block "
            "and nothing else.\n\n```python\n" + code + "\n```"
        )
        out.append(Request(id=f"code_edit/{r['task_id']}", cls="code_edit", messages=_chat(user)))
    return out


def _doc_qa(rows) -> list[Request]:
    out, seen = [], set()
    for r in rows:
        if r["context"] in seen:  # one question per passage keeps prompts distinct
            continue
        seen.add(r["context"])
        user = (
            "Read the passage and answer the question. First quote, word for word, the sentence or "
            "sentences from the passage that support the answer, then give the answer in one sentence."
            f"\n\nPassage:\n{r['context']}\n\nQuestion: {r['question']}"
        )
        out.append(Request(id=f"doc_qa/{r['id']}", cls="doc_qa", messages=_chat(user)))
    return out


def _math(rows) -> list[Request]:
    out = []
    for i, r in enumerate(rows):
        user = (
            "Solve the problem step by step, then give the final answer on its own line as "
            f"'#### <number>'.\n\n{r['question']}"
        )
        answer = r["answer"].split("####")[-1].strip()
        out.append(Request(id=f"math/{i}", cls="math", messages=_chat(user), meta={"answer": answer}))
    return out


def _open_chat(rows) -> list[Request]:
    keep = {"creative_writing", "brainstorming", "open_qa", "general_qa"}
    out = []
    for i, r in enumerate(rows):
        if r["category"] not in keep or r["context"].strip():
            continue
        out.append(
            Request(
                id=f"open_chat/{i}",
                cls="open_chat",
                messages=_chat(r["instruction"].strip()),
                meta={"category": r["category"]},
            )
        )
    return out


def build(per_class: int = 150, seed: int = 0, out_file: Path = DEFAULT_FILE) -> Path:
    from datasets import load_dataset  # laptop-only dependency

    sources = {
        "code_edit": (_code_edit, load_dataset("openai/openai_humaneval", split="test")),
        "doc_qa": (_doc_qa, load_dataset("rajpurkar/squad", split="validation")),
        "math": (_math, load_dataset("openai/gsm8k", "main", split="test")),
        "open_chat": (_open_chat, load_dataset("databricks/databricks-dolly-15k", split="train")),
    }
    rng = random.Random(seed)
    requests: list[Request] = []
    for cls in CLASSES:
        make, rows = sources[cls]
        items = make(rows)
        rng.shuffle(items)
        items = items[:per_class]
        if len(items) < per_class:
            print(f"warning: {cls} has only {len(items)} items")
        for j, item in enumerate(items):
            item.warmup = j < WARMUP_PER_CLASS
        requests.extend(items)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for r in requests:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    return out_file


def load(path: Path = DEFAULT_FILE) -> list[Request]:
    with Path(path).open(encoding="utf-8") as f:
        return [Request(**json.loads(line)) for line in f if line.strip()]


def pools(requests: list[Request]) -> tuple[dict[str, list[Request]], dict[str, list[Request]]]:
    """Split into (measured, warmup) pools per class."""
    measured: dict[str, list[Request]] = {c: [] for c in CLASSES}
    warmup: dict[str, list[Request]] = {c: [] for c in CLASSES}
    for r in requests:
        (warmup if r.warmup else measured)[r.cls].append(r)
    return measured, warmup


def ngram_overlap(prompt: str, output: str, n: int = 4) -> float:
    """Share of the output's word n-grams that also appear in the prompt.

    A cheap proxy for how much n-gram speculation could copy. Computed on
    whitespace words, not model tokens, so treat it as relative, not exact.
    """
    p, o = prompt.split(), output.split()
    if len(o) < n:
        return 0.0
    grams = {tuple(p[i : i + n]) for i in range(len(p) - n + 1)}
    hits = sum(tuple(o[i : i + n]) in grams for i in range(len(o) - n + 1))
    return hits / (len(o) - n + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--per-class", type=int, default=150)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, default=DEFAULT_FILE)
    s = sub.add_parser("stats")
    s.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = ap.parse_args()

    if args.cmd == "build":
        path = build(args.per_class, args.seed, args.out)
        print(f"wrote {path}")
        args.file = path
    reqs = load(args.file)
    counts = Counter((r.cls, r.warmup) for r in reqs)
    for cls in CLASSES:
        chars = [len(r.messages[-1]["content"]) for r in reqs if r.cls == cls]
        avg = sum(chars) / max(len(chars), 1)
        print(f"{cls:10s} measured={counts[(cls, False)]:4d} warmup={counts[(cls, True)]:3d} avg_prompt_chars={avg:,.0f}")


if __name__ == "__main__":
    main()

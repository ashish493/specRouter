"""Test the router's prompt classifier on prompts it was not written against.

    python tools/classifier_heldout.py

Two held-out sets, built from dataset rows that are NOT in data/workloads.jsonl:

  same_wording       the benchmark's own prompt templates on unused rows
                     (plus MBPP functions as a second source of code)
  different_wording  each class phrased another way, e.g. code with no ``` fence,
                     a passage with no "passage"/"context" label, math without
                     "step by step"

The rules in specrouter/router.py were written while looking at the benchmark file,
so its 97.8% there is optimistic. Do not tune the rules on these sets either, or
they stop being held out. Writes results/classifier_heldout.json (on D:).
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from specrouter import paths  # noqa: E402  (points the HF cache at D: before datasets loads)
from specrouter.router import classify  # noqa: E402
from specrouter.workloads import CLASSES, _chat, _code_edit, _doc_qa, _math, _open_chat, load  # noqa: E402

PER_CLASS = 150


def _user(req) -> str:
    return req.messages[-1]["content"]


def build_sets(seed: int = 1) -> dict[str, list[tuple[str, str, str]]]:
    """Return {set name: [(true class, form, user text)]}."""
    from datasets import load_dataset  # noqa: PLC0415

    used = {r.id for r in load()}
    rng = random.Random(seed)

    humaneval = load_dataset("openai/openai_humaneval", split="test")
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    squad = load_dataset("rajpurkar/squad", split="validation")
    gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")

    code = [r for r in _code_edit(humaneval) if r.id not in used]
    code += _code_edit([{"prompt": "", "canonical_solution": r["code"], "task_id": f"MBPP/{r['task_id']}"} for r in mbpp])
    doc = [r for r in _doc_qa(squad) if r.id not in used]
    math = [r for r in _math(gsm8k) if r.id not in used]
    chat = [r for r in _open_chat(dolly) if r.id not in used]
    pools = {"code_edit": code, "doc_qa": doc, "math": math, "open_chat": chat}
    for p in pools.values():
        rng.shuffle(p)
        del p[PER_CLASS:]

    same = [(cls, "benchmark template", _user(r)) for cls, items in pools.items() for r in items]

    # Raw fields for the re-worded set: rebuild from the same unused rows.
    def code_of(req) -> str:
        text = _user(req)
        return text.split("```python\n", 1)[1].rsplit("\n```", 1)[0]

    def passage_and_question(req) -> tuple[str, str]:
        body = _user(req).split("Passage:\n", 1)[1]
        passage, question = body.rsplit("\n\nQuestion: ", 1)
        return passage, question

    def gsm_question(req) -> str:
        return _user(req).split("'#### <number>'.\n\n", 1)[1]

    diff = []
    for i, r in enumerate(pools["code_edit"]):
        c = code_of(r)
        if i % 2 == 0:
            diff.append(("code_edit", "no fence", "Can you add type annotations to this? Keep the logic the same.\n\n" + c))
        else:
            diff.append(("code_edit", "bare fence", "Please rewrite this with type hints and a docstring:\n```\n" + c + "\n```"))
    for i, r in enumerate(pools["doc_qa"]):
        passage, question = passage_and_question(r)
        if i % 2 == 0:
            diff.append(("doc_qa", "unlabelled text", f"{passage}\n\nBased on the text above: {question} Cite the relevant sentence."))
        else:
            diff.append(("doc_qa", "Context:/Q: labels", f"Context: {passage}\nQ: {question}\nAnswer with a supporting quote."))
    for i, r in enumerate(pools["math"]):
        q = gsm_question(r)
        if i % 2 == 0:
            diff.append(("math", "show your work", f"{q}\nShow your work."))
        else:
            diff.append(("math", "bare question", q))
    for r in pools["open_chat"]:
        diff.append(("open_chat", "prefixed", "Quick question: " + _user(r)))
    return {"same_wording": same, "different_wording": diff}


def best_methods(rates_file: Path = paths.CONFIGS / "live_rates.json", methods=("draft", "suffix")) -> dict:
    """Fastest of the live router's two methods per (class, concurrency), from the phase 2 rate table."""
    rates = json.loads(rates_file.read_text(encoding="utf-8"))["rates"]
    levels = sorted({int(c) for m in methods for by_c in rates[m].values() for c in by_c})
    return {c: {cls: max(methods, key=lambda m: rates[m][cls].get(str(c), 0)) for cls in CLASSES} for c in levels}


def score(items: list[tuple[str, str, str]], best: dict | None = None) -> dict:
    confusion = Counter()
    by_form = defaultdict(lambda: [0, 0])
    for cls, form, text in items:
        pred = classify(_chat(text))
        confusion[(cls, pred)] += 1
        by_form[(cls, form)][0] += pred == cls
        by_form[(cls, form)][1] += 1
    correct = sum(n for (t, p), n in confusion.items() if t == p)
    per_class = {c: sum(n for (t, p), n in confusion.items() if t == c and p == c) /
                 max(1, sum(n for (t, _), n in confusion.items() if t == c)) for c in CLASSES}
    return {
        "n": len(items),
        "accuracy": correct / len(items),
        "per_class": per_class,
        "by_form": {f"{c} / {f}": {"accuracy": ok / n, "n": n} for (c, f), (ok, n) in sorted(by_form.items())},
        "confusion": {f"{t} -> {p}": n for (t, p), n in sorted(confusion.items()) if t != p},
        # A wrong class only costs speed if it maps to a different method.
        "same_method": {c: sum(n for (t, p), n in confusion.items() if b[t] == b[p]) / len(items)
                        for c, b in (best or {}).items()},
    }


def main() -> None:
    best = best_methods()
    results = {name: score(items, best) for name, items in build_sets().items()}
    for name, r in results.items():
        print(f"\n{name}: accuracy {100 * r['accuracy']:.1f}% on {r['n']} prompts")
        for form, v in r["by_form"].items():
            print(f"  {form:38s} {100 * v['accuracy']:5.1f}%  (n={v['n']})")
        for k, n in r["confusion"].items():
            print(f"    misrouted {k}: {n}")
        print("  sent to the same method as its true class would be (draft vs suffix):",
              ", ".join(f"C={c} {100 * v:.1f}%" for c, v in r["same_method"].items()))
    out = paths.RESULTS / "classifier_heldout.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

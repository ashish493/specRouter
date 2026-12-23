"""Per-request speculation router: classify the prompt, look at current load, pick a method.

Two parts:
  * `classify(messages)` - cheap rules that guess the workload class from the prompt alone.
  * `Policy` - a table of the best method per (class, concurrency), learned from a sweep.

    python -m specrouter.router results/<run_id> [--metric throughput|tpot]

prints the learned policy and an OFFLINE ESTIMATE of router vs every fixed method on
an even mix of classes. The estimate assumes a mixed batch behaves like the average of
single-class batches at the same concurrency; that is not guaranteed, and phase 4
(a live router) is what tests it.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .analyze import aggregate, read_jsonl
from .workloads import CLASSES, DEFAULT_FILE, load

_CODE = re.compile(r"```|^\s*(def|class|import|return)\s", re.M)
_NUMBER = re.compile(r"\d")


def classify(messages: list[dict]) -> str:
    """Guess the workload class from the last user message. Rules, not a model: fast and explainable."""
    text = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    lower = text.lower()
    if _CODE.search(text):
        return "code_edit"
    if len(text) > 600 and any(w in lower for w in ("passage", "document", "context", "article", "quote")):
        return "doc_qa"
    if len(_NUMBER.findall(text)) >= 2 and any(w in lower for w in ("step by step", "how many", "how much", "solve", "####")):
        return "math"
    return "open_chat"


@dataclass
class Policy:
    table: dict[tuple[str, int], str]  # (class, concurrency) -> method
    levels: list[int]

    @classmethod
    def from_summary(cls, summary: list[dict], metric: str = "throughput") -> "Policy":
        best: dict[tuple[str, int], tuple[float, str]] = {}
        for r in summary:
            if metric == "throughput":
                score = r["throughput_tok_s"]
            else:
                score = -r["tpot_p50"] if r["tpot_p50"] is not None else None
            if score is None:
                continue
            key = (r["cls"], r["concurrency"])
            if key not in best or score > best[key][0]:
                best[key] = (score, r["method"])
        table = {k: v[1] for k, v in best.items()}
        return cls(table=table, levels=sorted({c for _, c in table}))

    def choose(self, cls_: str, inflight: int) -> str:
        """Method for this class at the nearest measured level at or below `inflight` (lowest level if below all)."""
        level = max((c for c in self.levels if c <= max(inflight, 1)), default=self.levels[0])
        return self.table.get((cls_, level), "off")

    def to_json(self) -> dict:
        return {f"{c}@{k}": m for (c, k), m in sorted(self.table.items())}


def classifier_accuracy(workloads: Path = DEFAULT_FILE) -> tuple[float, Counter]:
    reqs = load(workloads)
    confusion = Counter((r.cls, classify(r.messages)) for r in reqs)
    correct = sum(n for (a, b), n in confusion.items() if a == b)
    return correct / len(reqs), confusion


def offline_estimate(summary: list[dict], policy: Policy, use_classifier: bool = True,
                     workloads: Path = DEFAULT_FILE) -> list[dict]:
    """Estimated throughput on an even class mix, per concurrency level, for each fixed method and the router."""
    idx = {(r["method"], r["cls"], r["concurrency"]): r for r in summary}
    methods = sorted({r["method"] for r in summary})
    classes = [c for c in CLASSES if any(r["cls"] == c for r in summary)]

    # How often each true class gets routed as each predicted class.
    route_mix: dict[str, Counter] = {c: Counter({c: 1}) for c in classes}
    if use_classifier and workloads.exists():
        route_mix = {c: Counter() for c in classes}
        for r in load(workloads):
            if r.cls in route_mix:
                route_mix[r.cls][classify(r.messages)] += 1

    rows = []
    for conc in policy.levels:
        def mix_throughput(pick) -> float | None:
            total = 0.0
            for cls_ in classes:
                cnt = route_mix[cls_]
                n = sum(cnt.values())
                for pred, k in cnt.items():
                    cell = idx.get((pick(pred), cls_, conc))
                    if not cell or cell["throughput_tok_s"] is None:
                        return None
                    total += (k / n) * cell["throughput_tok_s"] / len(classes)
            return total

        row = {"concurrency": conc}
        for m in methods:
            row[m] = mix_throughput(lambda _pred, m=m: m)
        row["router"] = mix_throughput(lambda pred: policy.choose(pred, conc))
        fixed = {m: row[m] for m in methods if row[m] is not None}
        if fixed and row["router"] is not None:
            best_m = max(fixed, key=fixed.get)
            row["best_fixed"] = best_m
            row["router_vs_best_fixed_pct"] = 100 * (row["router"] / fixed[best_m] - 1)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--metric", choices=["throughput", "tpot"], default="throughput")
    ap.add_argument("--oracle", action="store_true", help="route with the true class instead of the classifier")
    ap.add_argument("--exclude-c", type=int, nargs="*", default=[], help="concurrency levels to leave out")
    ap.add_argument("--rates-out", type=Path, help="also write the throughput table the live proxy routes with")
    args = ap.parse_args()

    cells = [c for c in read_jsonl(args.run_dir / "cells.jsonl") if c["concurrency"] not in args.exclude_c]
    summary = aggregate(cells)
    policy = Policy.from_summary(summary, args.metric)
    (args.run_dir / "policy.json").write_text(json.dumps(policy.to_json(), indent=2), encoding="utf-8")

    acc, confusion = classifier_accuracy()
    print(f"classifier accuracy on the workload file: {100 * acc:.1f}%")
    for (true, pred), n in sorted(confusion.items()):
        if true != pred:
            print(f"  {true} -> {pred}: {n}")
    print("\npolicy (class @ concurrency -> method):")
    for k, v in policy.to_json().items():
        print(f"  {k:16s} {v}")

    rows = offline_estimate(summary, policy, use_classifier=not args.oracle)
    methods = sorted({r["method"] for r in summary})
    print("\nOFFLINE ESTIMATE, even class mix, tokens/s (not a measurement):")
    print("  C    " + "".join(f"{m:>10s}" for m in methods) + f"{'router':>10s}   vs best fixed")
    for r in rows:
        vals = "".join(f"{(r[m] or 0):10.1f}" for m in methods)
        gain = r.get("router_vs_best_fixed_pct")
        print(f"  {r['concurrency']:<4d} {vals}{(r['router'] or 0):10.1f}   "
              + ("-" if gain is None else f"{gain:+.1f}% vs {r['best_fixed']}"))
    (args.run_dir / "router_estimate.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.rates_out:
        from .proxy import RateTable  # noqa: PLC0415  (keeps fastapi out of the offline path)

        table = {"source_run": args.run_dir.name, "excluded_concurrency": args.exclude_c,
                 "metric": "throughput_tok_s", "rates": RateTable.from_summary(summary).to_json()}
        args.rates_out.write_text(json.dumps(table, indent=2), encoding="utf-8")
        print(f"\nwrote rate table to {args.rates_out}")


if __name__ == "__main__":
    main()

"""Turn a sweep's cells.jsonl into tables, break-even points and charts.

    python -m specrouter.analyze results/<run_id>

Writes into the run folder:
    summary.csv     one row per method × class × concurrency (repeats averaged, spread kept)
    speedup.csv     throughput and per-token latency relative to `off` at the same class and concurrency
    report.md       break-even table, output-match check, prompt-overlap check
    speedup.png     throughput speedup vs concurrency, one panel per class
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import paths  # noqa: F401  (keeps the matplotlib cache on D:)
from .workloads import CLASSES, DEFAULT_FILE, load, ngram_overlap

# Fixed colour per method, never reassigned (default categorical slots, light mode).
METHOD_COLORS = {"ngram": "#257de0", "draft": "#f47230", "suffix": "#00b894", "router": "#6a4ce2"}
METHOD_MARKERS = {"ngram": "o", "draft": "s", "suffix": "^", "router": "D"}
INK, INK2, GRID = "#1a1a1a", "#666666", "#e7e7e7"

METRICS = ["throughput_tok_s", "tpot_p50", "tpot_p95", "ttft_p50", "e2e_p50", "e2e_p95", "acceptance_rate",
           "mean_acceptance_length", "mean_output_tokens"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate(cells: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for c in cells:
        groups[(c["method"], c["cls"], c["concurrency"])].append(c)
    rows = []
    for (method, cls, conc), cs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        row = {"method": method, "cls": cls, "concurrency": conc, "repeats": len(cs),
               "n_ok": sum(c["n_ok"] for c in cs), "n": sum(c["n"] for c in cs)}
        for m in METRICS:
            vals = [c[m] for c in cs if c.get(m) is not None]
            row[m] = float(np.mean(vals)) if vals else None
            if m == "throughput_tok_s" and len(vals) > 1:
                row["throughput_spread_pct"] = 100 * (max(vals) - min(vals)) / np.mean(vals)
        rows.append(row)
    return rows


def speedups(summary: list[dict], baseline: str = "off") -> list[dict]:
    base = {(r["cls"], r["concurrency"]): r for r in summary if r["method"] == baseline}
    out = []
    for r in summary:
        b = base.get((r["cls"], r["concurrency"]))
        if r["method"] == baseline or not b:
            continue
        thr = r["throughput_tok_s"] / b["throughput_tok_s"] if r["throughput_tok_s"] and b["throughput_tok_s"] else None
        tpot = b["tpot_p50"] / r["tpot_p50"] if r["tpot_p50"] and b["tpot_p50"] else None
        out.append({"method": r["method"], "cls": r["cls"], "concurrency": r["concurrency"],
                    "throughput_speedup": thr, "tpot_p50_speedup": tpot, "acceptance_rate": r["acceptance_rate"]})
    return out


def break_even(sp: list[dict], key: str = "throughput_speedup") -> list[dict]:
    """Per method and class: highest concurrency still faster than `off`, and the first one that is not."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in sp:
        groups[(r["method"], r["cls"])].append(r)
    out = []
    for (method, cls), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["concurrency"])
        faster = [r["concurrency"] for r in rs if r[key] is not None and r[key] > 1.0]
        slower = [r["concurrency"] for r in rs if r[key] is not None and r[key] <= 1.0]
        best = max((r for r in rs if r[key] is not None), key=lambda r: r[key], default=None)
        # Highest concurrency below which every measured level is faster (None if C=1 already isn't).
        safe_up_to = None
        for r in rs:
            if r[key] is None or r[key] <= 1.0:
                break
            safe_up_to = r["concurrency"]
        out.append({
            "method": method, "cls": cls,
            "faster_at": faster,
            "not_faster_at": slower,
            "faster_through": safe_up_to,
            "best_speedup": best[key] if best else None,
            "best_at": best["concurrency"] if best else None,
        })
    return out


def output_match(raw: list[dict]) -> dict[str, float]:
    """Greedy decoding should give the same text for every method. Share of requests matching `off`."""
    by_key: dict[tuple, dict[str, str]] = defaultdict(dict)
    for r in raw:
        if r.get("ok"):
            by_key[(r["id"], r["concurrency"], r["repeat"])][r["method"]] = r["text"]
    hits: dict[str, list[bool]] = defaultdict(list)
    for texts in by_key.values():
        if "off" in texts:
            for m, t in texts.items():
                if m != "off":
                    hits[m].append(t == texts["off"])
    return {m: sum(v) / len(v) for m, v in hits.items() if v}


def prompt_overlap(raw: list[dict], workloads: Path = DEFAULT_FILE) -> dict[str, float]:
    if not workloads.exists():
        return {}
    prompts = {r.id: r.messages[-1]["content"] for r in load(workloads)}
    vals: dict[str, list[float]] = defaultdict(list)
    for r in raw:
        if r.get("ok") and r["method"] == "off" and r["id"] in prompts:
            vals[r["cls"]].append(ngram_overlap(prompts[r["id"]], r["text"]))
    return {c: float(np.mean(v)) for c, v in vals.items() if v}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot_speedup(sp: list[dict], out: Path, title: str, key: str = "throughput_speedup",
                 ylabel: str = "Throughput vs no speculation (×)") -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = [c for c in CLASSES if any(r["cls"] == c for r in sp)]
    methods = [m for m in METHOD_COLORS if any(r["method"] == m for r in sp)]
    if not classes or not methods:
        return None
    values = [r[key] for r in sp if r[key] is not None]
    lo, hi = min(values + [1.0]), max(values + [1.0])
    pad = 0.08 * (hi - lo or 1)

    fig, axes = plt.subplots(1, len(classes), figsize=(3.6 * len(classes), 3.6), sharey=True, squeeze=False)
    for ax, cls in zip(axes[0], classes):
        ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        for m in methods:
            rs = sorted((r for r in sp if r["cls"] == cls and r["method"] == m and r[key] is not None),
                        key=lambda r: r["concurrency"])
            if not rs:
                continue
            xs, ys = [r["concurrency"] for r in rs], [r[key] for r in rs]
            ax.plot(xs, ys, color=METHOD_COLORS[m], lw=2, marker=METHOD_MARKERS[m], ms=6,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3, label=m)
        ax.set_xscale("log", base=2)
        concs = sorted({r["concurrency"] for r in sp if r["cls"] == cls})
        ax.set_xticks(concs, [str(c) for c in concs])
        ax.minorticks_off()
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(cls.replace("_", " "), color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Concurrent requests", color=INK2, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0][0].set_ylabel(ylabel, color=INK2, fontsize=9)
    axes[0][0].text(axes[0][0].get_xlim()[0], 1.0, " off = 1.0", color=INK2, fontsize=8, va="bottom")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(methods), frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def fmt(v, spec=".2f", none="-") -> str:
    return none if v is None else format(v, spec)


def analyze(run_dir: Path, exclude_c: tuple[int, ...] = (), baseline: str = "off") -> Path:
    cells = read_jsonl(run_dir / "cells.jsonl")
    if not cells:
        raise SystemExit(f"no cells.jsonl in {run_dir}")
    raw = read_jsonl(run_dir / "raw.jsonl")
    if exclude_c:
        cells = [c for c in cells if c["concurrency"] not in exclude_c]
        raw = [r for r in raw if r.get("concurrency") not in exclude_c]
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    env = json.loads((run_dir / "env.json").read_text(encoding="utf-8")) if (run_dir / "env.json").exists() else {}
    servers = read_jsonl(run_dir / "servers.jsonl")

    summary = aggregate(cells)
    sp = speedups(summary, baseline)
    be = break_even(sp)
    tag = "" if baseline == "off" else f"-vs-{baseline}"  # keep the default files when using another baseline
    write_csv(run_dir / "summary.csv", summary)
    write_csv(run_dir / f"speedup{tag}.csv", sp)
    title = f"{cfg.get('model', '?')} on {(env.get('gpus') or 'unknown GPU').splitlines()[0].split(',')[1].strip() if env.get('gpus') else 'unknown GPU'}"
    if cfg.get("backend") == "mock":
        title = "MOCK SERVER (plumbing test, not real results)"
    plot_speedup(sp, run_dir / f"speedup{tag}.png", title)
    plot_speedup(sp, run_dir / f"tpot_speedup{tag}.png", title, key="tpot_p50_speedup",
                 ylabel="Per-token speed vs no speculation (×)")

    lines = [f"# Run report: {run_dir.name}" + ("" if baseline == "off" else f" (baseline `{baseline}`)"), ""]
    if cfg.get("backend") == "mock":
        lines += ["> **Mock server run.** These numbers only test the pipeline. Do not quote them.", ""]
    lines += [f"- model: `{cfg.get('model')}`, draft: `{cfg.get('draft_model')}`",
              f"- vLLM: {env.get('vllm', '-')}, torch: {env.get('torch', '-')}, GPU: {env.get('gpus', '-')}",
              f"- max_tokens: {cfg.get('max_tokens')}, repeats: {cfg.get('repeats')}", ""]
    failed = [s for s in servers if not s.get("ok")]
    if failed:
        lines += ["## Servers that failed to start", ""]
        lines += [f"- **{s['method']}**: `{s.get('error', '')[-300:]}`" for s in failed] + [""]
    if exclude_c:
        lines += [f"> Concurrency {', '.join(map(str, exclude_c))} left out by hand (`--exclude-c`): "
                  "those cells are not in any table or chart below.", ""]
    errors = sum(c["n"] - c["n_ok"] for c in cells)
    lines += [f"Requests: {sum(c['n'] for c in cells)} sent, {errors} failed.", ""]

    lines += [f"## Break-even (throughput vs `{baseline}`)", "",
              f"`faster through C` = every level from 1 up to C beat `{baseline}`.", "",
              "| method | class | faster through C | faster at | not faster at | best speedup | at C |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['method']} | {r['cls']} | {fmt(r['faster_through'], 'd')} | {', '.join(map(str, r['faster_at'])) or '-'} | "
              f"{', '.join(map(str, r['not_faster_at'])) or '-'} | {fmt(r['best_speedup'])}× | {fmt(r['best_at'], 'd')} |"
              for r in be] + [""]

    lines += ["## Speedup table", "", "| method | class | C | throughput × | per-token × | acceptance |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['method']} | {r['cls']} | {r['concurrency']} | {fmt(r['throughput_speedup'])} | "
              f"{fmt(r['tpot_p50_speedup'])} | {fmt(r['acceptance_rate'])} |" for r in sp] + [""]

    match = output_match(raw)
    if match:
        lines += ["## Output match with `off` (greedy decoding should give identical text)", ""]
        lines += [f"- {m}: {100 * v:.1f}% identical" for m, v in sorted(match.items())]
        lines += ["", "Small mismatches can come from fp16 numerics and batching; large ones need a look.", ""]
    ov = prompt_overlap(raw)
    if ov and cfg.get("backend") != "mock":
        lines += ["## How much of the output is copied from the prompt (word 4-grams, `off` outputs)", ""]
        lines += [f"- {c}: {100 * v:.0f}%" for c, v in ov.items()] + [""]

    report = run_dir / f"report{tag}.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--exclude-c", type=int, nargs="*", default=[],
                    help="concurrency levels to leave out (e.g. a baseline cell known to be broken)")
    ap.add_argument("--baseline", default="off", help="method the speedups are measured against, e.g. off_noasync")
    args = ap.parse_args()
    print(f"wrote {analyze(args.run_dir, tuple(args.exclude_c), args.baseline)}")


if __name__ == "__main__":
    main()

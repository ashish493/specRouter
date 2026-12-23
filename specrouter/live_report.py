"""Report for a live run (phase 4): router vs fixed methods on the same GPUs.

    python -m specrouter.live_report results/<run_id>

Writes live_summary.csv, live_report.md and live_speedup.png into the run directory.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import GRID, INK, INK2, read_jsonl, write_csv

BASELINE = ("off_x2", "least_loaded")
LABELS = {
    ("draft_suffix", "router"): "router (draft + suffix)",
    ("draft_suffix", "least_loaded"): "draft + suffix, class-blind",
    ("draft_x2", "least_loaded"): "draft ×2",
    ("suffix_x2", "least_loaded"): "suffix ×2",
    ("ngram_x2", "least_loaded"): "ngram ×2",
    ("off_x2", "least_loaded"): "off ×2",
}
COLORS = {  # colour follows the method, as in the phase 2 charts
    ("draft_suffix", "router"): "#6a4ce2",
    ("draft_suffix", "least_loaded"): "#f2a600",
    ("draft_x2", "least_loaded"): "#f47230",
    ("suffix_x2", "least_loaded"): "#00b894",
    ("ngram_x2", "least_loaded"): "#257de0",
}
MARKERS = {("draft_suffix", "router"): "D", ("draft_suffix", "least_loaded"): "v",
           ("draft_x2", "least_loaded"): "s", ("suffix_x2", "least_loaded"): "^", ("ngram_x2", "least_loaded"): "o"}
FIXED = {("draft_x2", "least_loaded"), ("suffix_x2", "least_loaded"), ("ngram_x2", "least_loaded"), BASELINE}


def label(key) -> str:
    return LABELS.get(key, f"{key[0]} / {key[1]}")


def aggregate_live(cells: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for c in cells:
        groups[(c["setup"], c["policy"], c["concurrency"])].append(c)
    rows = []
    for (setup, policy, conc), cs in sorted(groups.items()):
        thr = [c["throughput_tok_s"] for c in cs if c["throughput_tok_s"]]
        routed = defaultdict(lambda: defaultdict(int))
        for c in cs:
            for backend, by_cls in c.get("routed", {}).items():
                for cls, n in by_cls.items():
                    routed[backend][cls] += n
        rows.append({
            "setup": setup, "policy": policy, "concurrency": conc, "repeats": len(cs),
            "throughput_tok_s": float(np.mean(thr)) if thr else None,
            "throughput_min": min(thr) if thr else None, "throughput_max": max(thr) if thr else None,
            "tpot_p50": float(np.mean([c["tpot_p50"] for c in cs if c["tpot_p50"] is not None] or [np.nan])),
            "ttft_p50": float(np.mean([c["ttft_p50"] for c in cs if c["ttft_p50"] is not None] or [np.nan])),
            "e2e_p50": float(np.mean([c["e2e_p50"] for c in cs if c["e2e_p50"] is not None] or [np.nan])),
            "e2e_p95": float(np.mean([c["e2e_p95"] for c in cs if c["e2e_p95"] is not None] or [np.nan])),
            "n_failed": sum(c["n"] - c["n_ok"] for c in cs),
            "routed": json.dumps({b: dict(v) for b, v in routed.items()}),
        })
    base = {r["concurrency"]: r["throughput_tok_s"] for r in rows if (r["setup"], r["policy"]) == BASELINE}
    for r in rows:
        b = base.get(r["concurrency"])
        r["speedup_vs_off"] = r["throughput_tok_s"] / b if b and r["throughput_tok_s"] else None
    return rows


def router_gain(rows: list[dict]) -> list[dict]:
    """Router throughput vs the best fixed setup (homogeneous servers) at each concurrency."""
    out = []
    for c in sorted({r["concurrency"] for r in rows}):
        at = {(r["setup"], r["policy"]): r for r in rows if r["concurrency"] == c}
        router = at.get(("draft_suffix", "router"))
        fixed = [(k, r) for k, r in at.items() if k in FIXED and r["throughput_tok_s"]]
        if not router or not fixed:
            continue
        best_key, best = max(fixed, key=lambda kr: kr[1]["throughput_tok_s"])
        blind = at.get(("draft_suffix", "least_loaded"))
        gain = router["throughput_tok_s"] / best["throughput_tok_s"] - 1
        # The difference only counts if the router's worst repeat beats the best fixed setup's best repeat.
        clear = router["throughput_min"] > best["throughput_max"]
        out.append({"concurrency": c, "router": router["throughput_tok_s"], "best_fixed": label(best_key),
                     "best_fixed_tok_s": best["throughput_tok_s"], "gain_pct": 100 * gain,
                     "beyond_repeat_spread": clear,
                     "vs_class_blind_pct": (100 * (router["throughput_tok_s"] / blind["throughput_tok_s"] - 1)
                                            if blind and blind["throughput_tok_s"] else None)})
    return out


def plot(rows: list[dict], out: Path, title: str) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    keys = [k for k in COLORS if any((r["setup"], r["policy"]) == k for r in rows)]
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
    concs = sorted({r["concurrency"] for r in rows})
    ax.text(concs[0], 1.0, " off ×2 = 1.0", color=INK2, fontsize=8, va="bottom")
    ends = []
    for k in keys:
        pts = sorted((r["concurrency"], r["speedup_vs_off"]) for r in rows
                     if (r["setup"], r["policy"]) == k and r["speedup_vs_off"])
        if not pts:
            continue
        xs, ys = zip(*pts)
        lw = 2.6 if k == ("draft_suffix", "router") else 2
        ax.plot(xs, ys, color=COLORS[k], lw=lw, marker=MARKERS[k], ms=7, mec="white", mew=1.5, label=label(k))
        ends.append((ys[-1], k))
    ax.set_xscale("log", base=2)
    ax.set_xticks(concs)
    ax.set_xticklabels([str(c) for c in concs])
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel("Concurrent requests (total, across 2 GPUs)", color=INK2, fontsize=9)
    ax.set_ylabel("Throughput vs no speculation (×)", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def fmt(v, spec=".1f", none="-") -> str:
    return none if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def report(run_dir: Path) -> Path:
    cells = read_jsonl(run_dir / "cells.jsonl")
    if not cells:
        raise SystemExit(f"no cells.jsonl in {run_dir}")
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    base = cfg.get("base_config", {})
    servers = read_jsonl(run_dir / "servers.jsonl")
    rows = aggregate_live(cells)
    gains = router_gain(rows)
    write_csv(run_dir / "live_summary.csv", rows)
    mock = base.get("backend") == "mock"
    title = "MOCK SERVER (plumbing test, not real results)" if mock else f"{base.get('model')}: live, 2 servers per setup"
    plot(rows, run_dir / "live_speedup.png", title)

    lines = [f"# Live router report: {run_dir.name}", ""]
    if mock:
        lines += ["> **Mock server run.** These numbers only test the pipeline. Do not quote them.", ""]
    lines += [f"- model `{base.get('model')}`, draft `{base.get('draft_model')}`, max_tokens {base.get('max_tokens')}, "
              f"repeats {cfg.get('repeats')}",
              f"- server flags: `{' '.join(base.get('server_args', []))}`",
              "- traffic: equal shares of code_edit, doc_qa, math, open_chat, shuffled; same requests for every setup",
              f"- requests: {sum(c['n'] for c in cells)} sent, {sum(c['n'] - c['n_ok'] for c in cells)} failed", ""]
    failed = [s for s in servers if not s.get("ok")]
    if failed:
        lines += ["## Servers that failed to start", ""]
        lines += [f"- {s['setup']} GPU {s['gpu']} {s['method']}: `{s.get('error', '')[-300:]}`" for s in failed] + [""]

    lines += ["## Router vs best fixed setup", "",
              "`clear` = the router's slowest repeat beat the best fixed setup's fastest repeat.", "",
              "| C | router tok/s | best fixed | its tok/s | gain | clear | vs class-blind |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {g['concurrency']} | {fmt(g['router'])} | {g['best_fixed']} | {fmt(g['best_fixed_tok_s'])} | "
              f"{fmt(g['gain_pct'], '+.1f')}% | {'yes' if g['beyond_repeat_spread'] else 'no'} | "
              f"{fmt(g['vs_class_blind_pct'], '+.1f')}% |" for g in gains] + [""]

    lines += ["## All setups", "", "| setup | C | tok/s (min-max) | × off | tpot p50 ms | ttft p50 ms | e2e p95 s |",
              "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (label((r["setup"], r["policy"])), r["concurrency"])):
        lines.append(f"| {label((r['setup'], r['policy']))} | {r['concurrency']} | {fmt(r['throughput_tok_s'])} "
                     f"({fmt(r['throughput_min'])}-{fmt(r['throughput_max'])}) | {fmt(r['speedup_vs_off'], '.2f')} | "
                     f"{fmt(1000 * r['tpot_p50'], '.0f')} | {fmt(1000 * r['ttft_p50'], '.0f')} | {fmt(r['e2e_p95'], '.1f')} |")
    lines += ["", "## Where the router sent each class (all repeats)", ""]
    for r in rows:
        if (r["setup"], r["policy"]) == ("draft_suffix", "router"):
            routed = json.loads(r["routed"])
            parts = "; ".join(f"{b}: " + ", ".join(f"{c} {n}" for c, n in sorted(v.items())) for b, v in routed.items())
            lines.append(f"- C={r['concurrency']}: {parts}")
    report_path = run_dir / "live_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    print(f"wrote {report(args.run_dir)}")


if __name__ == "__main__":
    main()

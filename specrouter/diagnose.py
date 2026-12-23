"""Find why `off` is slow at one request, then re-measure C=1 for every method with the fix.

    python -m specrouter.diagnose --config configs/sweep_c1fix.json --gpu 0

Phase 1 starts the `off` server once per variant of the server flags, warms it up the
same way the full sweep did, then times C=1 and C=2 on the same math prompts. A variant
is "slow" when its C=1 time per token (second half of the C=1 requests, since the
slowdown built up over the first minute in the full run) is more than `slow_ratio`
times its C=2 time per token.

Phase 2 picks the fix: the original flags if they were not slow this time, otherwise
the first variant in `fix_preference` that started and was not slow. It then runs a
normal sweep at the `rerun` concurrency levels for every method with those flags.

Results in <run_id>/:
    diag.jsonl     one row per (variant, concurrency) with per-request timings
    decision.json  which variants were slow and which flags phase 2 used
    logs/          diag_<variant>.log server logs, gpu_<variant>.csv clock samples
    rerun/         a normal sweep run directory (cells.jsonl, raw.jsonl, ...)
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import paths
from .client import run_closed_loop
from .gpulog import GpuSampler
from .server import Server
from .sweep import append_jsonl, environment, gpu_memory, load_config, run, summarize_cell
from .workloads import load, pools

AS_RUN = "as_run"


def load_diag_config(path: Path) -> dict:
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    base = load_config(path.parent / cfg["base"])
    cfg["base_config"] = base
    d = cfg.setdefault("diag", {})
    d.setdefault("class", "math")
    d.setdefault("c1_requests", 10)
    d.setdefault("c2_requests", 8)
    d.setdefault("slow_ratio", 1.5)
    d.setdefault("variants", [{"name": AS_RUN}])
    d.setdefault("fix_preference", [v["name"] for v in d["variants"] if v["name"] != AS_RUN])
    cfg.setdefault("rerun", {"concurrency": [1]})
    return cfg


def apply_variant(server_args: list, variant: dict) -> list[str]:
    """Drop each flag in variant["drop"] (with its value, if it has one), then append variant["add"]."""
    args = [str(a) for a in server_args]
    for flag in variant.get("drop", []):
        out, i = [], 0
        while i < len(args):
            if args[i] == flag:
                i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
                continue
            out.append(args[i])
            i += 1
        args = out
    return args + [str(a) for a in variant.get("add", [])]


def judge(c1_tpots: list[float], c2_tpots: list[float], ratio: float) -> dict:
    """Compare C=1 (second half of requests) with C=2 time per token."""
    tail = c1_tpots[len(c1_tpots) // 2:]
    c1 = float(np.median(tail)) if tail else None
    c2 = float(np.median(c2_tpots)) if c2_tpots else None
    slow = None if c1 is None or c2 is None else c1 > ratio * c2
    return {"c1_tail_tpot": c1, "c2_tpot": c2, "ratio": None if slow is None else c1 / c2, "slow": slow}


def choose_fix(verdicts: dict[str, dict], preference: list[str]) -> tuple[str | None, str]:
    """Return (variant name or None, reason)."""
    base = verdicts.get(AS_RUN)
    if base and base.get("ok") and base.get("slow") is False:
        return AS_RUN, "original flags were not slow this time"
    for name in preference:
        v = verdicts.get(name)
        if v and v.get("ok") and v.get("slow") is False:
            return name, f"first variant in fix_preference that started and was not slow"
    return None, "no variant fixed the C=1 slowdown"


def timed(server: Server, model_id: str, reqs, concurrency: int, max_tokens: int) -> tuple[dict, list[float]]:
    results, t0, t1 = asyncio.run(run_closed_loop(server.url, model_id, reqs, concurrency, max_tokens))
    ordered = sorted((r for r in results if r.ok and r.tpot is not None), key=lambda r: r.t_end)
    return summarize_cell(results, t0, t1), [r.tpot for r in ordered]


def diagnose(cfg: dict, run_dir: Path, gpu: str | None) -> dict:
    base, d = cfg["base_config"], cfg["diag"]
    measured, warmup = pools(load(Path(base.get("workloads", paths.DATA / "workloads.jsonl"))))
    pool = measured[d["class"]]
    rng = random.Random(0)
    c1_reqs = rng.sample(pool, min(len(pool), d["c1_requests"]))
    c2_reqs = rng.sample(pool, min(len(pool), d["c2_requests"]))
    warm = [r for cls in base["classes"] for r in warmup[cls]][: base["warmup_requests"]]
    warm_c = max(1, min(max(base["concurrency"]), len(warm)))

    verdicts: dict[str, dict] = {}
    for variant in d["variants"]:
        name = variant["name"]
        vcfg = copy.deepcopy(base)
        vcfg["server_args"] = apply_variant(base.get("server_args", []), variant)
        print(f"[diag {name}] server_args: {' '.join(vcfg['server_args'])}", flush=True)
        server = Server(base["backend"], base["model"], "off", vcfg, base["port"], run_dir / "logs" / f"diag_{name}.log", gpu)
        with GpuSampler(run_dir / "logs" / f"gpu_{name}.csv", gpu):
            try:
                server.start()
            except (RuntimeError, TimeoutError) as e:
                print(f"[diag {name}] FAILED to start: {str(e)[-500:]}", flush=True)
                verdicts[name] = {"ok": False, "error": str(e)[-2000:], "server_args": vcfg["server_args"]}
                continue
            try:
                model_id = server.served_model()
                asyncio.run(run_closed_loop(server.url, model_id, warm, warm_c, base["max_tokens"]))
                rows = {}
                for c, reqs in ((1, c1_reqs), (2, c2_reqs)):
                    cell, tpots = timed(server, model_id, reqs, c, base["max_tokens"])
                    rows[c] = tpots
                    append_jsonl(run_dir / "diag.jsonl", [{
                        "variant": name, "concurrency": c, "server_args": vcfg["server_args"],
                        "startup_s": server.startup_s, **cell, "tpots_by_finish": tpots,
                    }])
                v = {"ok": True, "server_args": vcfg["server_args"], "startup_s": server.startup_s,
                     **judge(rows[1], rows[2], d["slow_ratio"])}
                verdicts[name] = v
                print(f"[diag {name}] C=1 tail tpot {1000 * (v['c1_tail_tpot'] or 0):.1f} ms, "
                      f"C=2 tpot {1000 * (v['c2_tpot'] or 0):.1f} ms -> {'SLOW' if v['slow'] else 'ok'}", flush=True)
            finally:
                server.stop()
                time.sleep(3)
    return verdicts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--results-dir", type=Path, default=paths.RESULTS)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--skip-rerun", action="store_true", help="phase 1 only")
    args = ap.parse_args()

    cfg = load_diag_config(args.config)
    run_id = args.run_id or f"{cfg.get('name', args.config.stem)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(environment(cfg["base_config"]), indent=2), encoding="utf-8")

    verdicts = diagnose(cfg, run_dir, args.gpu)
    fix, reason = choose_fix(verdicts, cfg["diag"]["fix_preference"])
    decision = {"verdicts": verdicts, "fix": fix, "reason": reason,
                "server_args": verdicts[fix]["server_args"] if fix else None, "gpu": gpu_memory()}
    (run_dir / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"[diag] fix: {fix} ({reason})", flush=True)

    if fix and not args.skip_rerun:
        rcfg = copy.deepcopy(cfg["base_config"])
        rcfg.update(cfg["rerun"])
        rcfg["server_args"] = verdicts[fix]["server_args"]
        rcfg["name"] = f"{cfg.get('name', 'diag')}-rerun"
        rcfg["fix_variant"] = fix
        run(rcfg, run_dir / "rerun", args.gpu)
    print(f"results: {run_dir}")


if __name__ == "__main__":
    main()

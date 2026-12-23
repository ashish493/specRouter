"""Run a benchmark sweep: every method × class × concurrency level × repeat.

    python -m specrouter.sweep --config configs/sweep_mock.json        # laptop, mock server
    python -m specrouter.sweep --config configs/sweep_smoke.json       # Kaggle, vLLM

Results go to results/<run_id>/:
    raw.jsonl      one row per request
    cells.jsonl    one row per cell (method, class, concurrency, repeat), written as each cell finishes
    servers.jsonl  startup time and GPU memory per server
    env.json       versions and hardware
    logs/          one server log per method

Rerunning with the same --run-id skips cells already in cells.jsonl, so a
crashed run can resume.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paths
from .client import acceptance_from_delta, run_closed_loop, scrape_spec_metrics
from .gpulog import GpuSampler
from .server import Server
from .workloads import CLASSES, Request, load, pools


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("backend", "vllm")
    cfg.setdefault("classes", list(CLASSES))
    cfg.setdefault("repeats", 1)
    cfg.setdefault("max_tokens", 256)
    cfg.setdefault("min_requests", 16)
    cfg.setdefault("requests_per_slot", 4)
    cfg.setdefault("warmup_requests", 8)
    cfg.setdefault("port", 8100)
    return cfg


def pick_requests(pool: list[Request], cls: str, concurrency: int, repeat: int, cfg: dict) -> list[Request]:
    """Same prompts for every method at a given (class, concurrency, repeat), so methods are compared like for like."""
    n = min(len(pool), max(cfg["min_requests"], concurrency * cfg["requests_per_slot"]))
    seed = int(hashlib.sha256(f"{cls}|{concurrency}|{repeat}".encode()).hexdigest()[:8], 16)
    return random.Random(seed).sample(pool, n)


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarize_cell(results, t0: float, t1: float) -> dict:
    ok = [r for r in results if r.ok]
    toks = sum(r.output_tokens or 0 for r in ok)
    dur = t1 - t0
    ttft = [r.ttft for r in ok if r.ttft is not None]
    tpot = [r.tpot for r in ok if r.tpot is not None]
    e2e = [r.e2e for r in ok if r.e2e is not None]
    return {
        "n": len(results),
        "n_ok": len(ok),
        "duration_s": dur,
        "output_tokens": toks,
        "throughput_tok_s": toks / dur if dur > 0 else None,
        "req_s": len(ok) / dur if dur > 0 else None,
        "ttft_p50": _pct(ttft, 50),
        "ttft_p95": _pct(ttft, 95),
        "tpot_mean": float(np.mean(tpot)) if tpot else None,
        "tpot_p50": _pct(tpot, 50),
        "tpot_p95": _pct(tpot, 95),
        "e2e_p50": _pct(e2e, 50),
        "e2e_p95": _pct(e2e, 95),
        "mean_output_tokens": toks / len(ok) if ok else None,
    }


def gpu_memory() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _ram_gb() -> float | None:
    try:  # Linux (Kaggle)
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        pass
    return None


def environment(cfg: dict) -> dict:
    env = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "backend": cfg["backend"],
        "gpus": gpu_memory(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
    }
    if cfg["backend"] == "vllm":
        try:
            import vllm  # noqa: PLC0415

            env["vllm"] = vllm.__version__
        except ImportError:
            env["vllm"] = None
        try:
            import torch  # noqa: PLC0415

            env["torch"] = torch.__version__
            env["cuda"] = torch.version.cuda
        except ImportError:
            pass
    return env


def done_cells(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            keys.add((c["method"], c["cls"], c["concurrency"], c["repeat"]))
    return keys


def append_jsonl(path: Path, rows) -> None:
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(cfg: dict, run_dir: Path, gpu: str | None = None, methods: list[str] | None = None) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(environment(cfg), indent=2), encoding="utf-8")

    measured, warmup = pools(load(Path(cfg.get("workloads", paths.DATA / "workloads.jsonl"))))
    cells_path, raw_path = run_dir / "cells.jsonl", run_dir / "raw.jsonl"
    finished = done_cells(cells_path)
    methods = methods or cfg["methods"]

    for method in methods:
        todo = [
            (cls, c, rep)
            for rep in range(cfg["repeats"])
            for cls in cfg["classes"]
            for c in cfg["concurrency"]
            if (method, cls, c, rep) not in finished
        ]
        if not todo:
            print(f"[{method}] all cells done, skipping")
            continue
        print(f"[{method}] starting server ({len(todo)} cells to run)", flush=True)
        sampler = GpuSampler(run_dir / "logs" / f"gpu_{method}.csv", None).__enter__()
        server = Server(cfg["backend"], cfg["model"], method, cfg, cfg["port"], run_dir / "logs" / f"{method}.log", gpu)
        try:
            server.start()
        except (RuntimeError, TimeoutError) as e:
            print(f"[{method}] FAILED to start: {e}", flush=True)
            sampler.__exit__(None, None, None)
            append_jsonl(run_dir / "servers.jsonl", [{"method": method, "ok": False, "error": str(e)[-2000:]}])
            continue
        try:
            model_id = server.served_model()
            append_jsonl(run_dir / "servers.jsonl", [{
                "method": method, "ok": True, "startup_s": server.startup_s, "gpu_memory": gpu_memory(),
                "cmd": server.cmd,
            }])
            # Warm up at the highest concurrency so Triton kernels for large batches are compiled before measuring.
            warm = [r for cls in cfg["classes"] for r in warmup[cls]][: cfg["warmup_requests"]]
            warm_c = max(1, min(cfg.get("warmup_concurrency") or max(cfg["concurrency"]), len(warm)))
            asyncio.run(run_closed_loop(server.url, model_id, warm, warm_c, cfg["max_tokens"]))

            for cls, c, rep in todo:
                reqs = pick_requests(measured[cls], cls, c, rep, cfg)
                before = asyncio.run(scrape_spec_metrics(server.url))
                results, t0, t1 = asyncio.run(run_closed_loop(server.url, model_id, reqs, c, cfg["max_tokens"]))
                after = asyncio.run(scrape_spec_metrics(server.url))
                cell = {"method": method, "cls": cls, "concurrency": c, "repeat": rep, **summarize_cell(results, t0, t1),
                        **acceptance_from_delta(before, after)}
                append_jsonl(raw_path, [{"method": method, "concurrency": c, "repeat": rep, **r.row()} for r in results])
                append_jsonl(cells_path, [cell])
                errors = [r.error for r in results if not r.ok]
                acc = cell["acceptance_rate"]
                print(
                    f"[{method}] {cls:9s} C={c:<3d} rep={rep} ok={cell['n_ok']}/{cell['n']} "
                    f"tok/s={cell['throughput_tok_s'] or 0:7.1f} tpot_p50={1000 * (cell['tpot_p50'] or 0):6.1f}ms "
                    f"accept={'-' if acc is None else f'{acc:.2f}'}"
                    + (f"  first error: {errors[0][:200]}" if errors else ""),
                    flush=True,
                )
        finally:
            server.stop()
            sampler.__exit__(None, None, None)
            time.sleep(3)  # let the GPU memory free before the next server
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-id", default=None, help="results/<run-id>; default: <config name>-<timestamp>")
    ap.add_argument("--results-dir", type=Path, default=paths.RESULTS)
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the servers, e.g. 0")
    ap.add_argument("--methods", nargs="*", default=None, help="subset of the config's methods")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_id = args.run_id or f"{cfg.get('name', args.config.stem)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out = run(cfg, args.results_dir / run_id, args.gpu, args.methods)
    print(f"results: {out}")


if __name__ == "__main__":
    main()

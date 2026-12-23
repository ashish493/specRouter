"""Phase 4: measure the router live, against fixed methods on the same two GPUs.

    python -m specrouter.live --config configs/live_full.json

Every setup is two vLLM servers (one per GPU) behind `specrouter.proxy`, fed a mixed
stream of all four prompt classes in equal shares, closed-loop at each total
concurrency level:

    draft_x2      draft + draft,   least-loaded        (best single method, offline)
    draft_suffix  draft + suffix,  router              (the policy under test)
    draft_suffix  draft + suffix,  least-loaded        (same servers, no classification)
    suffix_x2     suffix + suffix, least-loaded
    off_x2        off + off,       least-loaded        (no speculation)

Every setup gets the same requests at a given (concurrency, repeat). A server is
restarted only when the method on its GPU changes, and every new server is warmed
up on its own before any measuring.

Results in <run_id>/: cells.jsonl (one row per setup, policy, concurrency, repeat,
with routing counts and per-backend acceptance), raw.jsonl, servers.jsonl, logs/.
Report: python -m specrouter.live_report <run_dir>
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from . import paths
from .client import acceptance_from_delta, run_closed_loop, scrape_spec_metrics
from .diagnose import apply_variant
from .gpulog import GpuSampler
from .server import Server
from .sweep import append_jsonl, environment, gpu_memory, load_config, summarize_cell
from .workloads import Request, load, pools


def load_live_config(path: Path) -> dict:
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    base = load_config(path.parent / cfg["base"])
    base["server_args"] = apply_variant(base.get("server_args", []), cfg.get("variant", {}))
    cfg["base_config"] = base
    cfg.setdefault("gpus", ["0", "1"])
    cfg.setdefault("concurrency", [4, 8, 16, 32, 64])
    cfg.setdefault("repeats", 2)
    cfg.setdefault("min_requests", 32)
    cfg.setdefault("requests_per_slot", 4)
    cfg.setdefault("server_warmup_requests", base["warmup_requests"])
    cfg.setdefault("server_warmup_concurrency", 32)
    cfg.setdefault("base_port", 8101)
    cfg.setdefault("proxy_port", 8200)
    cfg["rates_path"] = str((path.parent / cfg["rates"]).resolve()) if cfg.get("rates") else None
    return cfg


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def mixed_requests(measured: dict[str, list[Request]], classes: list[str], concurrency: int, repeat: int,
                   cfg: dict) -> list[Request]:
    """Equal share of each class, shuffled; identical for every setup at this (concurrency, repeat)."""
    n = max(cfg["min_requests"], concurrency * cfg["requests_per_slot"])
    per = math.ceil(n / len(classes))
    reqs = []
    for cls in classes:
        pool = measured[cls]
        reqs += random.Random(_seed("live", cls, concurrency, repeat)).sample(pool, min(per, len(pool)))
    random.Random(_seed("live-mix", concurrency, repeat)).shuffle(reqs)
    return reqs


class Proxy:
    def __init__(self, backends: list[tuple[str, str]], policy: str, rates: str | None, port: int, log_path: Path):
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [sys.executable, "-m", "specrouter.proxy", "--port", str(port), "--policy", policy]
        for method, url in backends:
            self.cmd += ["--backend", f"{method}={url}"]
        if rates:
            self.cmd += ["--rates", rates]
        self.log_path, self.proc = log_path, None

    def start(self, timeout: float = 60) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("a", encoding="utf-8")
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, cwd=paths.ROOT)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"proxy exited with {self.proc.returncode}; see {self.log_path}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError("proxy did not come up")

    def get(self, path: str):
        return httpx.get(f"{self.url}{path}", timeout=10).json()

    def post(self, path: str):
        return httpx.post(f"{self.url}{path}", timeout=10).json()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def per_class(results) -> dict:
    out = {}
    for cls in sorted({r.cls for r in results}):
        ok = [r for r in results if r.cls == cls and r.ok]
        tp = [r.tpot for r in ok if r.tpot is not None]
        out[cls] = {
            "n_ok": len(ok),
            "output_tokens": sum(r.output_tokens or 0 for r in ok),
            "tpot_p50": float(np.median(tp)) if tp else None,
            "ttft_p50": float(np.median([r.ttft for r in ok])) if ok else None,
            "e2e_p50": float(np.median([r.e2e for r in ok])) if ok else None,
        }
    return out


def done_cells(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(c["setup"], c["policy"], c["concurrency"], c["repeat"]) for c in rows}


def run_live(cfg: dict, run_dir: Path) -> Path:
    base = cfg["base_config"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(environment(base), indent=2), encoding="utf-8")
    measured, warmup = pools(load(Path(base.get("workloads", paths.DATA / "workloads.jsonl"))))
    classes = base["classes"]
    warm = [r for cls in classes for r in warmup[cls]][: cfg["server_warmup_requests"]]
    cells_path, raw_path = run_dir / "cells.jsonl", run_dir / "raw.jsonl"
    finished = done_cells(cells_path)
    running: dict[int, tuple[str, Server]] = {}
    model_id = None
    sampler = GpuSampler(run_dir / "logs" / "gpu.csv", None).__enter__()

    try:
        for setup in cfg["setups"]:
            name, methods = setup["name"], setup["backends"]
            todo = [(p, c, rep) for p in setup["policies"] for rep in range(cfg["repeats"])
                    for c in cfg["concurrency"] if (name, p, c, rep) not in finished]
            if not todo:
                print(f"[{name}] all cells done, skipping", flush=True)
                continue
            ok = True
            for i, method in enumerate(methods):
                if i in running and running[i][0] == method:
                    continue
                if i in running:
                    running.pop(i)[1].stop()
                    time.sleep(3)
                gpu = cfg["gpus"][i] if i < len(cfg["gpus"]) else None
                server = Server(base["backend"], base["model"], method, base, cfg["base_port"] + i,
                                run_dir / "logs" / f"{name}_gpu{i}_{method}.log", gpu)
                print(f"[{name}] starting {method} on GPU {gpu}", flush=True)
                try:
                    server.start()
                except (RuntimeError, TimeoutError) as e:
                    print(f"[{name}] {method} FAILED to start: {str(e)[-500:]}", flush=True)
                    append_jsonl(run_dir / "servers.jsonl", [{"setup": name, "gpu": gpu, "method": method,
                                                              "ok": False, "error": str(e)[-2000:]}])
                    ok = False
                    break
                model_id = model_id or server.served_model()
                wc = max(1, min(cfg["server_warmup_concurrency"], len(warm)))
                asyncio.run(run_closed_loop(server.url, model_id, warm, wc, base["max_tokens"]))
                running[i] = (method, server)
                append_jsonl(run_dir / "servers.jsonl", [{"setup": name, "gpu": gpu, "method": method, "ok": True,
                                                          "startup_s": server.startup_s, "cmd": server.cmd,
                                                          "gpu_memory": gpu_memory()}])
            if not ok:
                continue
            urls = [running[i][1].url for i in range(len(methods))]
            for policy in setup["policies"]:
                proxy = Proxy(list(zip(methods, urls)), policy, cfg["rates_path"], cfg["proxy_port"],
                              run_dir / "logs" / "proxy.log")
                try:
                    proxy.start()
                except (RuntimeError, TimeoutError) as e:
                    print(f"[{name}/{policy}] proxy FAILED: {e}", flush=True)
                    continue
                try:
                    for p, c, rep in todo:
                        if p != policy:
                            continue
                        reqs = mixed_requests(measured, classes, c, rep, cfg)
                        proxy.post("/reset")
                        before = [asyncio.run(scrape_spec_metrics(u)) for u in urls]
                        results, t0, t1 = asyncio.run(run_closed_loop(proxy.url, model_id, reqs, c, base["max_tokens"]))
                        after = [asyncio.run(scrape_spec_metrics(u)) for u in urls]
                        stats = proxy.get("/stats")
                        cell = {
                            "setup": name, "policy": policy, "backends": methods, "concurrency": c, "repeat": rep,
                            **summarize_cell(results, t0, t1),
                            "per_class": per_class(results),
                            "routed": {b["name"]: b["routed"] for b in stats["backends"]},
                            "acceptance": {f"{i}:{m}": acceptance_from_delta(before[i], after[i])
                                           for i, m in enumerate(methods)},
                        }
                        append_jsonl(raw_path, [{"setup": name, "policy": policy, "concurrency": c, "repeat": rep,
                                                 **r.row()} for r in results])
                        append_jsonl(cells_path, [cell])
                        split = ", ".join(f"{k}={sum(v.values())}" for k, v in cell["routed"].items())
                        errors = [r.error for r in results if not r.ok]
                        print(f"[{name}/{policy}] C={c:<3d} rep={rep} ok={cell['n_ok']}/{cell['n']} "
                              f"tok/s={cell['throughput_tok_s'] or 0:7.1f} tpot_p50={1000 * (cell['tpot_p50'] or 0):6.1f}ms "
                              f"routed: {split}" + (f"  first error: {errors[0][:200]}" if errors else ""), flush=True)
                finally:
                    proxy.stop()
    finally:
        for _, server in running.values():
            server.stop()
        sampler.__exit__(None, None, None)
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--results-dir", type=Path, default=paths.RESULTS)
    ap.add_argument("--gpu", default=None, help="ignored: the config's `gpus` list places the servers")
    args = ap.parse_args()
    cfg = load_live_config(args.config)
    run_id = args.run_id or f"{cfg.get('name', args.config.stem)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    print(f"results: {run_live(cfg, args.results_dir / run_id)}")


if __name__ == "__main__":
    main()

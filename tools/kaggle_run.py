"""Push a sweep to Kaggle as a private GPU script, check on it, and download its results.

    python tools/kaggle_run.py push smoke      # bundle code + workloads, push, start on T4
    python tools/kaggle_run.py status smoke
    python tools/kaggle_run.py pull smoke      # -> results/kaggle/<slug>/

Reads only the username from ~/.kaggle/kaggle.json; the Kaggle CLI handles the key.
All staging and downloads stay under the project folder (D:).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from specrouter import paths  # noqa: E402  (sets TMP/TEMP to D: before the CLI runs)

BUNDLE_GLOBS = ["specrouter/*.py", "configs/*.json", "data/workloads.jsonl"]
DEFAULT_VLLM = "vllm==0.35.0"  # version the smoke test passed on; pin so runs stay comparable


def username() -> str:
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    return json.loads(cfg.read_text())["username"]


def slug_for(config: str) -> str:
    return f"specrouter-{config}"


def bundle_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in BUNDLE_GLOBS:
            for f in sorted(ROOT.glob(pattern)):
                z.write(f, f.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["kaggle", *args]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    out = (p.stdout + p.stderr).strip()
    if out:
        print(out)
    if check and p.returncode != 0:
        raise SystemExit(f"kaggle CLI failed ({p.returncode})")
    return p


def push(config: str, vllm_spec: str, accelerator: str) -> None:
    cfg_file = ROOT / "configs" / f"sweep_{config}.json"
    if not cfg_file.exists():
        raise SystemExit(f"no such config: {cfg_file}")
    slug = slug_for(config)
    kdir = paths.TMP / "kaggle" / slug
    kdir.mkdir(parents=True, exist_ok=True)

    script = (ROOT / "kaggle" / "run_sweep.py").read_text(encoding="utf-8")
    script = script.replace("__SWEEP_CONFIG__", config).replace("__VLLM_SPEC__", vllm_spec)
    script = script.replace("__BUNDLE_B64__", bundle_b64())
    (kdir / "run_sweep.py").write_text(script, encoding="utf-8")

    meta = {
        "id": f"{username()}/{slug}",
        "title": slug.replace("-", " "),
        "code_file": "run_sweep.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size_kb = (kdir / "run_sweep.py").stat().st_size / 1024
    print(f"staged {kdir} (script {size_kb:.0f} KB)")
    kaggle("kernels", "push", "-p", str(kdir), "--accelerator", accelerator)


def status(config: str) -> None:
    kaggle("kernels", "status", f"{username()}/{slug_for(config)}", check=False)


def pull(config: str) -> None:
    slug = slug_for(config)
    dest = paths.RESULTS / "kaggle" / slug
    dest.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{username()}/{slug}", "-p", str(dest), "-o")
    print(f"downloaded to {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "status", "pull"])
    ap.add_argument("config", help="sweep config name, e.g. smoke -> configs/sweep_smoke.json")
    ap.add_argument("--vllm", default=DEFAULT_VLLM, help="pip spec for vLLM, e.g. 'vllm==0.32.0'")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    args = ap.parse_args()
    {"push": lambda: push(args.config, args.vllm, args.accelerator),
     "status": lambda: status(args.config),
     "pull": lambda: pull(args.config)}[args.action]()


if __name__ == "__main__":
    main()

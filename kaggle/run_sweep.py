"""Kaggle kernel entry point for a SpecRouter sweep.

tools/kaggle_run.py fills in the three placeholders below and pushes this file
as a private Kaggle script. The project code and workload file travel inside
it as a base64 zip, so no Kaggle dataset is needed.
"""

import base64
import io
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

SWEEP_CONFIG = "__SWEEP_CONFIG__"
VLLM_SPEC = "__VLLM_SPEC__"
BUNDLE_B64 = "__BUNDLE_B64__"

WORK = Path("/kaggle/working")
SRC = Path("/kaggle/tmp/specrouter_src")
OUT = WORK / "results"
STATUS = WORK / "status.json"


def sh(cmd, log_name=None, check=True):
    print("$", " ".join(cmd), flush=True)
    log = open(OUT / log_name, "w") if log_name else None
    try:
        p = subprocess.run(cmd, stdout=log or None, stderr=subprocess.STDOUT if log else None, text=True)
    finally:
        if log:
            log.close()
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}")
    return p.returncode


def write_status(**kw):
    STATUS.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))).extractall(SRC)
    write_status(stage="unpacked", config=SWEEP_CONFIG)

    sh(["nvidia-smi"], "nvidia-smi.txt", check=False)
    t0 = time.time()
    sh([sys.executable, "-m", "pip", "install", "-q", "--progress-bar", "off", VLLM_SPEC], "pip_install.log")
    write_status(stage="installed", install_s=round(time.time() - t0), config=SWEEP_CONFIG)
    sh([sys.executable, "-m", "pip", "freeze"], "pip_freeze.txt", check=False)

    env = dict(os.environ, PYTHONPATH=str(SRC), VLLM_LOGGING_LEVEL="INFO")
    run_id = f"{SWEEP_CONFIG}-{time.strftime('%Y%m%d-%H%M%S')}"
    cfg_path = SRC / "configs" / f"sweep_{SWEEP_CONFIG}.json"
    run_cfg = json.loads(cfg_path.read_text())
    entry = run_cfg.get("entry", "specrouter.sweep")  # e.g. specrouter.diagnose
    gpus = run_cfg.get("cuda_visible_devices", "0")  # "0,1" for tensor parallel across both T4s
    cmd = [sys.executable, "-m", entry, "--config", str(cfg_path),
           "--run-id", run_id, "--results-dir", str(OUT), "--gpu", gpus]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=SRC, env=env).returncode
    write_status(stage="finished", returncode=code, run_id=run_id, total_s=round(time.time() - t0), config=SWEEP_CONFIG)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        OUT.mkdir(parents=True, exist_ok=True)
        write_status(stage="error", error=traceback.format_exc()[-3000:], config=SWEEP_CONFIG)
        raise

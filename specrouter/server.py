"""Start and stop one inference server per speculation method.

`backend="vllm"` runs `vllm serve` (Kaggle/Linux only).
`backend="mock"` runs `specrouter.mock_server`, for testing the pipeline on the laptop.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import paths


def load_methods(path: Path = paths.CONFIGS / "methods.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def speculative_config(method: str, draft_model: str | None, methods: dict | None = None) -> dict | None:
    methods = methods or load_methods()
    if method not in methods:
        raise KeyError(f"unknown method {method!r}; known: {sorted(methods)}")
    spec = methods[method]
    if spec is None:
        return None
    text = json.dumps(spec)
    if "{draft_model}" in text:
        if not draft_model:
            raise ValueError(f"method {method!r} needs draft_model in the sweep config")
        text = text.replace("{draft_model}", draft_model)
    return json.loads(text)


def build_command(backend: str, model: str, method: str, port: int, cfg: dict) -> list[str]:
    if backend == "mock":
        return [sys.executable, "-m", "specrouter.mock_server", "--port", str(port), "--method", method]
    cmd = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port), "--seed", "0"]
    cmd += [str(a) for a in cfg.get("server_args", [])]
    cmd += [str(a) for a in cfg.get("method_server_args", {}).get(method, [])]  # e.g. off_noasync
    spec = speculative_config(method, cfg.get("draft_model"))
    if spec is not None:
        cmd += ["--speculative-config", json.dumps(spec)]
        cmd += [str(a) for a in cfg.get("spec_server_args", [])]
    return cmd


class Server:
    def __init__(self, backend: str, model: str, method: str, cfg: dict, port: int, log_path: Path, gpu: str | None = None):
        self.backend, self.model, self.method, self.port = backend, model, method, port
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = build_command(backend, model, method, port, cfg)
        self.log_path = log_path
        self.gpu = gpu
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None
        self.startup_timeout = float(cfg.get("startup_timeout_s", 1200))

    def __enter__(self) -> "Server":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        env = os.environ.copy()
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.gpu
        env.setdefault("PYTHONPATH", str(paths.ROOT))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("w", encoding="utf-8")
        log.write("$ " + " ".join(self.cmd) + "\n\n")
        log.flush()
        kwargs = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=paths.ROOT, **kwargs)
        self._wait_healthy()
        self.startup_s = time.perf_counter() - t0

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.method} server exited with code {self.proc.returncode}; see {self.log_path}\n{self.tail()}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"{self.method} server not healthy after {self.startup_timeout:.0f}s; see {self.log_path}")

    def served_model(self) -> str:
        r = httpx.get(f"{self.url}/v1/models", timeout=10)
        r.raise_for_status()
        return r.json()["data"][0]["id"]

    def tail(self, n: int = 40) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def stop(self) -> None:
        if not self.proc or self.proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                self.proc.terminate()
            else:
                os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=60)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            if os.name == "nt":
                self.proc.kill()
            else:
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=30)

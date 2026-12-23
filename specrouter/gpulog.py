"""Log GPU clocks, power, utilisation and temperature once a second while something runs.

T4s slow their clocks under sustained load (power cap 70 W, and heat), so per-token times
drift with temperature. Every run logs this so a slow cell can be told apart from a slow method.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class GpuSampler:
    """Log SM/memory clocks, power, utilisation and temperature once a second while a server runs."""

    FIELDS = "timestamp,index,pstate,clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu"

    def __init__(self, path: Path, gpu: str | None):
        self.path, self.gpu, self.proc, self.fh = path, gpu, None, None

    def __enter__(self):
        if shutil.which("nvidia-smi"):
            cmd = ["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv", "-l", "1"]
            if self.gpu is not None:
                cmd += ["-i", str(self.gpu)]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = self.path.open("w", encoding="utf-8")
            self.proc = subprocess.Popen(cmd, stdout=self.fh, stderr=subprocess.STDOUT)
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.fh:
            self.fh.close()

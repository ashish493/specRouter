"""Combine the phase 2 run (C >= 2) with a re-measured C=1 row into one run folder.

    python tools/merge_c1.py <phase2_run_dir> <rerun_dir> <out_dir>

Copies every cell and request row from the phase 2 run except concurrency 1, adds the
rerun's concurrency 1 cells and rows, and writes MERGED.md saying where each part came
from and which server flags each used. The original folders are not changed.
Then: python -m specrouter.analyze <out_dir>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def merge(main: Path, rerun: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "env.json"):
        shutil.copy2(main / name, out / name)
    cells = [dict(c, source=main.name) for c in read_jsonl(main / "cells.jsonl") if c["concurrency"] != 1]
    cells += [dict(c, source=rerun.name) for c in read_jsonl(rerun / "cells.jsonl") if c["concurrency"] == 1]
    raw = [r for r in read_jsonl(main / "raw.jsonl") if r.get("concurrency") != 1]
    raw += [r for r in read_jsonl(rerun / "raw.jsonl") if r.get("concurrency") == 1]
    write_jsonl(out / "cells.jsonl", cells)
    write_jsonl(out / "raw.jsonl", raw)
    write_jsonl(out / "servers.jsonl", read_jsonl(main / "servers.jsonl") + read_jsonl(rerun / "servers.jsonl"))
    main_cfg = json.loads((main / "config.json").read_text(encoding="utf-8"))
    rerun_cfg = json.loads((rerun / "config.json").read_text(encoding="utf-8"))
    same = main_cfg.get("server_args") == rerun_cfg.get("server_args")
    (out / "MERGED.md").write_text("\n".join([
        f"# Merged run: {out.name}", "",
        f"- C >= 2: `{main}` with flags `{' '.join(main_cfg.get('server_args', []))}`",
        f"- C = 1: `{rerun}` with flags `{' '.join(rerun_cfg.get('server_args', []))}`"
        + (f" (fix variant `{rerun_cfg.get('fix_variant')}`)" if rerun_cfg.get("fix_variant") else ""),
        "- " + ("Both parts used the same server flags." if same else
                "The two parts used different server flags: compare methods within the C=1 row, "
                "and treat C=1 vs C>=2 comparisons with care."),
        "",
    ]), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    print(f"wrote {merge(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))}")

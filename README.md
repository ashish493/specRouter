# SpecRouter

When does speculative decoding make LLM serving faster, and when does it slow it down?
Can a router that picks the method per request beat every fixed setting?

Status: **phases 1-4 done on Kaggle (results in [FINDINGS.md](FINDINGS.md)): live, the router beat two
draft-model servers by 3-5.5% at total concurrency 8-64 and a class-blind pair by 17-38%. On 7B (two T4s) speculation gained less and broke even earlier.**
Phases, models and risks are in [PLAN.md](PLAN.md).

## Layout

| Path | What it is |
|---|---|
| `specrouter/workloads.py` | builds `data/workloads.jsonl`: 150 prompts each of code edit, doc QA, math, open chat |
| `specrouter/client.py` | closed-loop streaming load generator; reads vLLM's speculation counters |
| `specrouter/server.py` | starts and stops one vLLM (or mock) server per method |
| `specrouter/sweep.py` | runs method × class × concurrency × repeat; resumable |
| `specrouter/analyze.py` | summary tables, speedup vs `off`, break-even points, charts |
| `specrouter/router.py` | prompt classifier, learned policy, offline estimate; `--rates-out` writes the proxy's rate table |
| `specrouter/diagnose.py` | tests server-flag variants for the slow C=1 baseline, then reruns C=1 with the fix |
| `specrouter/proxy.py` | OpenAI-compatible routing proxy in front of several vLLM servers (`router` or `least_loaded`) |
| `specrouter/live.py` | phase 4: router vs fixed methods, two servers per setup on 2× T4, mixed traffic |
| `specrouter/live_report.py` | phase 4 tables and chart |
| `specrouter/mock_server.py` | fake server for laptop testing (numbers are meaningless) |
| `kaggle/run_sweep.py` | Kaggle kernel entry point (runs the module named by the config's `entry`, default the sweep) |
| `tools/kaggle_run.py` | push a sweep to Kaggle, check status, download results |

## Commands (PowerShell, from `D:\specRouter`)

Local test run against the mock server:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

```powershell
.venv\Scripts\python.exe -m specrouter.sweep --config configs/sweep_mock.json --run-id mock-test
```

```powershell
.venv\Scripts\python.exe -m specrouter.analyze results/mock-test
```

Kaggle (private script on 2× T4):

```powershell
.venv\Scripts\python.exe tools/kaggle_run.py push smoke
```

```powershell
.venv\Scripts\python.exe tools/kaggle_run.py status smoke
```

```powershell
.venv\Scripts\python.exe tools/kaggle_run.py pull smoke
```

Then analyze the downloaded run (folder name printed by the run):

```powershell
.venv\Scripts\python.exe -m specrouter.analyze results/kaggle/specrouter-smoke/results/<run_id>
```

Live router study (phase 4). The proxy routes with a rate table built from the phase 2 run:

```powershell
.venv\Scripts\python.exe -m specrouter.router results/kaggle/specrouter-full/results/full-20261222-142435 --exclude-c 1 --rates-out configs/live_rates.json
```

```powershell
.venv\Scripts\python.exe -m specrouter.live --config configs/sweep_live_mock.json --run-id live-mock-test
```

```powershell
.venv\Scripts\python.exe -m specrouter.live_report results/live-mock-test
```

On Kaggle: `tools/kaggle_run.py push live` (config `configs/sweep_live.json`).

## Storage

Everything stays on D: under this folder: `specrouter/paths.py` points the Hugging Face,
pip and matplotlib caches and `TMP`/`TEMP` at `.cache/` and `.tmp/` on import.
Kaggle downloads go to `results/kaggle/`.

## Caveats to keep in mind

- Mock-server numbers only test the code. Never quote them.
- The router's classifier rules were written with this workload file in view, so its
  accuracy on this file (97.8%) is optimistic. Test it on new prompts before claiming it.
- The offline router estimate assumes a mixed batch behaves like the average of
  single-class batches. Only the live test (phase 4) measures the real effect.

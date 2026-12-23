# SpecRouter: plan

**Question.** When does speculative decoding speed up LLM serving, and when does it slow it down?
Can a router that picks the method per request (n-gram, draft model, or off) beat every fixed setting?

## Hardware split

| Where | What runs there | Why |
|---|---|---|
| Laptop (RTX 3050 4 GB, Windows) | Writing code, unit tests, end-to-end runs against a **mock server**, analysis and charts | vLLM needs Linux. WSL isn't installed, and its disk would sit on C:, which is nearly full |
| Kaggle (2× T4 16 GB, about 30 GPU hours a week) | All real vLLM runs | Linux plus enough memory for a 3B target and a draft model |

**Storage rule:** every cache, model, dataset, temp file and result lives under `D:\specRouter`.
`specrouter/paths.py` points `HF_HOME`, `PIP_CACHE_DIR`, `TMP` and `TEMP` there before anything runs.

## Models

| Role | Model | Notes |
|---|---|---|
| Target (main) | `Qwen/Qwen2.5-3B-Instruct`, fp16 | ~6 GB; same vocabulary (151,936) as the draft |
| Draft | `Qwen/Qwen2.5-0.5B-Instruct`, fp16 | ~1 GB |
| Target (smoke test) | `Qwen/Qwen2.5-1.5B-Instruct` | fast startup |
| Bigger target (phase 4b) | `Qwen/Qwen2.5-7B-Instruct`, fp16, tensor parallel over both T4s | ~15 GB, so it needs both GPUs; vocabulary is 152,064, so draft-model speculation with 0.5B may fail: the smoke test decides |

T4 has no bfloat16, so every server runs with `--dtype half`.

## Methods compared

| Name | vLLM `--speculative-config` |
|---|---|
| `off` | none |
| `ngram` | `{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}` |
| `draft` | `{"method":"draft_model","model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":4}` |
| `suffix` (optional) | `{"method":"suffix","num_speculative_tokens":8,"suffix_decoding_corpus_tokens":0}`, with the cross-request corpus off so repeated benchmark prompts can't inflate it |

Decoding is greedy (`temperature=0`), so every method should produce the same text and only speed differs.

## Workloads (fixed file: `data/workloads.jsonl`)

| Class | Source | How much of the output appears in the prompt |
|---|---|---|
| `code_edit` | HumanEval: "add type hints and a docstring, return the full code" | high |
| `doc_qa` | SQuAD: answer and quote the supporting sentence | medium |
| `math` | GSM8K: solve step by step | low, predictable |
| `open_chat` | Dolly: creative writing, brainstorming, open questions | low |

## What each run measures

Load is closed-loop: `C` workers each send their next request as soon as the last one finishes. Each cell is one combination of method, class and concurrency level. For every cell:

- output throughput (tokens/s) and requests/s
- time to first token (p50, p95)
- time per output token (mean, p50, p95) and end-to-end latency (p50, p95)
- acceptance rate and mean acceptance length, from the change in vLLM's `/metrics` counters across the cell

Concurrency levels: 1, 2, 4, 8, 16, 32.

## Phases

| # | Phase | Where | GPU hours | Done when |
|---|---|---|---|---|
| 0 | Build the harness and test it end to end against the mock server | laptop | 0 | `pytest` passes and a mock sweep produces a summary and charts |
| 1 | **Smoke test:** install vLLM, run 1.5B with off, n-gram and draft at C=1 and C=4 | Kaggle | ~1 | all three methods start on a T4 and report acceptance numbers |
| 2 | **Break-even study:** 3B target, 4 classes × 6 levels × 3–4 methods, 2 repeats | Kaggle | ~6–8 | speedup-vs-concurrency chart per class; break-even level per method and class |
| 3 | **Router, offline:** build the per-class, per-load policy from phase 2 and estimate it on mixed traffic | laptop | 0 | estimated gain over the best fixed setting, stated as an estimate |
| 4 | **Router, live:** a proxy in front of one vLLM server per method, replaying mixed traffic | Kaggle | ~4 | measured router vs fixed settings at the same GPU budget |
| 4b | **Bigger target:** Qwen2.5-7B-Instruct fp16 split over both T4s (tensor parallel 2), same 0.5B draft. Smoke test first (`smoke7b`): the 7B vocabulary (152,064) differs from the draft's (151,936), so draft-model speculation may not start; if it fails, run 7B with n-gram and suffix only. Then the full sweep (`full7b`) | Kaggle | ~0.7 + ~5 | break-even chart for 7B next to 3B: does the break-even point move with model size? |
| 5 | Write-up, charts, CV line; file any vLLM bug found as an issue | laptop | 0 | blog post and repo |

### Phase 4 design (settled after phase 2)
vLLM fixes the speculation method when a server starts, so a router needs one server per method.
Phase 2's policy only uses two methods in practice: suffix for code_edit and doc_qa, the draft model
for math and open_chat. So every phase 4 setup is **two servers, one per T4, behind the same proxy**:

| Setup | GPU 0 | GPU 1 | Proxy policy |
|---|---|---|---|
| router | draft | suffix | `router`: per-request speed estimate from the phase 2 table, for the prompt's class at each server's load |
| class-blind (ablation) | draft | suffix | `least_loaded` |
| draft ×2 | draft | draft | `least_loaded` |
| suffix ×2 | suffix | suffix | `least_loaded` |
| off ×2 | off | off | `least_loaded` (baseline) |

Same GPUs, same proxy and same requests for every setup, so the only difference is which
method serves which request. Traffic is an even, shuffled mix of the four classes, closed-loop at
total concurrency 4-64. The class-blind row separates "two different methods" from "routing by class".

## Risks

- **T4 support.** vLLM's floor is compute capability 7.5, which the T4 just meets; speculative decoding on T4 is unverified. Phase 1 decides this. Fallback: run phase 2 on Modal's L4 credits.
- **Kaggle variance.** Shared hosts are noisy: run every cell twice and report the spread.
- **Mock results are not findings.** The mock server only tests plumbing; never quote its numbers.

## Layout

```
specrouter/   paths, workloads, client, server launcher, sweep, analysis, router, mock server
configs/      methods.json and sweep configs (smoke, full)
data/         workloads.jsonl (built once, shipped to Kaggle)
kaggle/       kernel entry script
tools/        push a run to Kaggle, download its results
results/      one folder per run: raw per-request rows, summary.csv, charts
tests/        unit tests
```

# Findings: full study (run `full-20261222-142435`)

Qwen2.5-3B-Instruct (target) with Qwen2.5-0.5B-Instruct (draft), vLLM 0.35.0, one Tesla T4, fp16,
greedy decoding, max 256 output tokens, 2 repeats. 8,704 requests, 0 failed. Run time 2 h 40 min.

Files: `results/kaggle/specrouter-full/results/full-20261222-142435/`
(`report.md`, `speedup.png`, `tpot_speedup.png`, `summary.csv`, `speedup.csv`, `policy.json`, `router_estimate.json`).

## The C=1 baseline: diagnosis

In the full run, `off` at one request ran at 107-110 ms per token, against 33 ms at two requests, which
made every C=1 speedup read 4-11x. A diagnostic run (`results/kaggle/specrouter-c1fix/`) on a fresh
Kaggle machine tested the original flags and four variants (async scheduling off, default batched-token
budget, piecewise CUDA graphs only, the model's own generation config), logging GPU clocks each second.

- The 110 ms stall did not come back. With the original flags `off` ran at 35-37 ms per token at C=1
  in all 8 rerun cells.
- **The T4 throttles.** While decoding a single request it sat at 100% utilisation and about 68 W
  (its cap is 70 W). As it heated from 58 to 80 C, its core clock fell from 1245 to 450 MHz and per-token
  time rose from 27 to 40 ms. So per-token times on a T4 depend on its temperature, which depends on the
  host and on what ran before. The full run's machine was most likely throttling much harder; it logged
  no clocks, so this cannot be confirmed.
- A milder single-request penalty remains: one request was 16-35% slower per token than two in every
  variant except with async scheduling off (exactly 1.00), and n-gram on open chat, which makes almost no
  drafts, still reads 1.37x at C=1. So **C=1 speedups below are likely overstated by up to about 30%**.

The C=1 row now comes from the rerun, which used exactly the same server flags as the main run
(merged copy: `results/merged-full-c1fix/`, built by `tools/merge_c1.py`). Every run now logs GPU clocks.

| class | C=1 throughput vs `off` (treat as an upper bound) |
|---|---|
| code_edit | suffix 4.77x, ngram 3.57x, draft 2.87x |
| doc_qa | suffix 2.65x, ngram 2.33x, draft 2.19x |
| math | draft 2.65x, suffix 1.91x, ngram 1.72x |
| open_chat | draft 1.84x, suffix 1.40x, ngram 1.37x |

## Results at C = 2 to 32 (throughput vs `off`)

| class | best method at C=2 | at C=32 | where speculation stops paying |
|---|---|---|---|
| code_edit | suffix 3.50x | suffix 1.59x, draft 1.41x | never, in this range |
| doc_qa | suffix 1.98x | draft 1.06x, ngram 1.04x | suffix by C=32; draft/ngram near 1.0x at C=32 |
| math | draft 2.15x | draft 1.33x | ngram and suffix after C=8 |
| open_chat | draft 1.70x | all below 1.0x | ngram and suffix after C=4; draft after C=16 |

- Prompt-copying methods (n-gram, suffix) win where the answer copies the prompt: 82% of code_edit output
  and 50% of doc_qa output repeats word 4-grams from the prompt, against 5% for math and 2% for open chat.
- The draft model wins on math and open chat, where little is copied but a small model can still guess well
  (acceptance 0.80 on math, 0.45 on open chat).
- Every method loses ground as concurrency rises; at C=32 n-gram and suffix are 0.4-0.8x on math and open chat.
- Output identical to `off`: draft 91.7%, ngram 91.2%, suffix 90.7% (fp16 numerics and batching).

## Router (offline estimate, not a measurement)

Policy: pick the best method per (prompt class, concurrency) from this run; classify prompts with
the rule-based classifier (97.8% on this workload file, optimistic because the rules were written with
these prompts in view). Even mix of the four classes:

| C | best single method | router | gain |
|---|---|---|---|
| 2 | draft 109.1 tok/s | 125.6 | +15.2% |
| 4 | draft 171.6 | 198.7 | +15.8% |
| 8 | draft 285.0 | 319.5 | +12.1% |
| 16 | draft 417.9 | 447.3 | +7.0% |
| 32 | draft 587.2 | 610.2 | +3.9% |

At C=1 (merged row) the router estimate is +10.9% over the best single method there (suffix).

The estimate assumes each class runs at the measured per-class speed, which ignores mixing classes in one
batch and the cost of switching methods. The live router (next section) measured about a third of it.

## Router, live (`results/kaggle/specrouter-live/results/live-20261222-200913/`)

Two vLLM servers (one per T4) behind the OpenAI-compatible proxy, the same shuffled even mix of the four
classes for every setup, total concurrency 4-64 (so 2-32 per server), 3 repeats, 11,520 requests, 0 failed.
Report: `live_report.md`, chart `live_speedup.png`.

| total C | router (draft + suffix) | best fixed: draft ×2 | gain | clear of noise | vs same pair, class-blind |
|---|---|---|---|---|---|
| 4 | 222.2 tok/s | 227.9 | -2.5% | no | +16.6% |
| 8 | 347.4 | 337.9 | +2.8% | yes | +17.7% |
| 16 | 608.0 | 576.0 | +5.5% | yes | +28.0% |
| 32 | 902.1 | 859.6 | +4.9% | no | +33.1% |
| 64 | 1191.1 | 1156.3 | +3.0% | no | +38.0% |

("clear" = the router's slowest repeat beat draft ×2's fastest.)

- **The offline estimate overstated the gain about 3×.** It predicted +16% at 4 requests per server; live,
  at total C=8, the gain was +2.8%. The estimate let every class run its best method at the measured
  per-class speed. Live, the suffix server carries all of code_edit plus most of doc_qa, and its acceptance
  (27-39%) is well below what code_edit alone reached; the draft server gets math plus open chat, and its
  acceptance fell from 64-72% (draft ×2) to 58-61%.
- **Classification is what makes it work.** The same two servers balanced without looking at the prompt
  were 17-38% slower than the router, and below `off` from C=32 (suffix at high load is slower than no
  speculation: 0.64× at C=64).
- Router vs `off ×2`: 1.86× at C=4 down to 1.12× at C=64; draft ×2: 1.90× to 1.08×.
- Router TTFT p50 was lower than draft ×2 at every level (148 vs 195 ms at C=4, 457 vs 574 ms at C=64);
  e2e p95 was similar (within 1 s).
- Routing worked as designed: code_edit went to suffix (575 of 576 requests), math and open chat
  to draft, doc_qa mostly to suffix.

## 7B full sweep (`results/kaggle/specrouter-full7b/results/full7b-20261222-203021/`)

Qwen2.5-7B-Instruct across both T4s (tensor parallel 2), all four classes, C = 1-32, 2 repeats, max_tokens 256;
methods off, off with `--no-async-scheduling`, ngram, suffix (the 0.5B draft is refused: vocabulary
152,064 vs 151,936). 8,704 requests, 0 failed. Break-even below is from C=2 (`--exclude-c 1`).

**C=1 is unusable again.** `off` ran at 67-71 ms/token at C=1 against 34-35 ms at C=2; `--no-async-scheduling`,
the flag that removed the stall on 3B, only brought it to 57-58 ms. So on the two-GPU 7B setup that flag is not
a fix, and every C=1 speedup in `report-vs-off_noasync.md` (up to 5.6×) is inflated.

| method, class | faster through C: 3B | 7B | speedup at C=2: 3B | 7B | at C=32: 7B |
|---|---|---|---|---|---|
| suffix, code_edit | 32 | 32 | 3.50× | 2.41× | 1.14× |
| suffix, doc_qa | 16 | 16 | 1.98× | 1.78× | 0.93× |
| suffix, math | 8 | 4 | 1.31× | 1.29× | 0.56× |
| suffix, open_chat | 4 | 2 | 1.05× | 1.00× | 0.37× |
| ngram, code_edit | 32 | 32 | 2.92× | 2.29× | 1.30× |
| ngram, math | 8 | 4 | 1.35× | 1.35× | 0.76× |
| ngram, open_chat | 4 | 2 | 1.17× | 1.15× | 0.57× |

- **The bigger model gained less, and broke even earlier** on math and open chat (C=8 -> 4 and 4 -> 2).
  At C=2 the math and open-chat speedups match 3B, and so does acceptance; they fall off faster with load.
  code_edit is different: acceptance dropped (suffix 0.53 -> 0.33, ngram 0.59 -> 0.41), so 7B copies less of
  the prompt when editing code, which explains most of its smaller gain.
- Likely reason for the earlier break-even, not tested here: split across two T4s over PCIe, 7B decodes at 34 ms/token at C=2, close to
  3B on one GPU, so a target step is not much more expensive than before, while every verification step adds
  cross-GPU communication. The usual argument that speculation pays more on bigger models assumes a target
  step that gets expensive; tensor parallelism on cheap GPUs breaks that.
- Same shape as 3B: copying classes stay ahead through C=32 (code_edit), non-copying classes fall below 1.0×.

## Other caveats

- Absolute speeds are low for a T4 (about 30 tok/s per request at C=2), likely because vLLM 0.35.0 runs
  Qwen2.5 through the Transformers modeling backend with Triton attention on this GPU. Ratios are relative to this setup.
- 16-32 requests per cell, 2 repeats: small samples, so treat differences under about 10% as noise.

## Classifier on held-out prompts (`tools/classifier_heldout.py`)

The rules were written while looking at the benchmark file, so they were tested on 600 prompts from
dataset rows the benchmark never used, in two forms. The rules were not changed after this test.

| set | class accuracy | sent to the right method (draft vs suffix), C=2-8 | at C=16-32 |
|---|---|---|---|
| benchmark wording, unseen rows (+ MBPP code) | 97.7% | 98.8% | 100% |
| different wording | 78.8% | 86.3% | 100% |

- Different wording breaks two rules. Document Q&A with no "passage"/"context" label is never recognised
  (0 of 75), and about 30% of math questions without the expected keywords are labelled open chat.
- Math read as open chat costs nothing: both go to the draft model. The costly error is unlabelled document
  Q&A going to the draft server instead of suffix, which phase 2 puts at roughly 5-10% slower for those
  requests at low load and nothing at C>=16, where the policy sends doc_qa to the draft model anyway.
- A sturdier rule would key on what speculation actually feeds on (a long prompt the answer will copy from)
  rather than on wording. Any such change needs a fresh test set, since this one has now been seen.

## 7B smoke test (`results/kaggle/specrouter-smoke7b/`)

Qwen2.5-7B-Instruct, fp16, tensor parallel over both T4s (about 12.3 GB used per GPU).

- **Draft-model speculation with Qwen2.5-0.5B is refused by vLLM**: "draft model should have the same
  vocabulary size. Target model vocab_size=152064. Draft model vocab_size=151936." Qwen2.5's 0.5B-3B models
  share one vocabulary size and its 7B+ models another, so no small Qwen2.5 model can draft for 7B in vLLM.
  The full 7B sweep therefore compares `off`, `ngram` and `suffix` only.
- **The single-request stall reproduced**: `off` at C=1 ran at 104-105 ms per token against 36-38 ms at C=2,
  while n-gram on open chat (3% acceptance, so almost no drafts) ran at 36.7 ms at C=1. That makes 2 of 3
  sessions. The full 7B sweep adds a second baseline, `off_noasync` (`--no-async-scheduling`), since in the
  diagnostic only that setting removed the single-request penalty.
- Early 7B numbers (8 requests per cell, so rough): suffix 1.6x and ngram 1.3x on code edits at C=4;
  on open chat both are at about 0.8x already at C=4.

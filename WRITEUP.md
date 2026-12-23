# When does speculative decoding pay off? A break-even study and a per-request router

*Draft.*

## The question

Speculative decoding lets a cheap proposer guess several tokens that the main model then checks in one pass.
When the guesses are good and the GPU has spare compute, decoding gets faster. When the guesses are poor,
or the GPU is already busy serving many requests, the checking work is wasted and serving gets slower.

So two questions:

1. **Where is the break-even point?** At what load does each speculation method stop helping, and does it
   depend on what the requests look like?
2. **Can a router do better than any single setting?** vLLM fixes the speculation method when a server
   starts. A router in front of several servers could send each request to the method that suits it.

## Setup

- **Models:** Qwen2.5-3B-Instruct as the main model, Qwen2.5-0.5B-Instruct as the draft model, fp16.
  (7B: the same shape, smaller gains, earlier break-even; Result 4.)
- **Serving:** vLLM 0.35.0 on a Kaggle Tesla T4 (16 GB), greedy decoding, up to 256 output tokens.
- **Methods:** `off` (no speculation); `ngram` (copies 4 tokens from the prompt when they match);
  `suffix` (suffix-tree lookup over the prompt and output so far, up to 8 tokens, no cross-request corpus);
  `draft` (the 0.5B model proposes 4 tokens).
- **Workloads,** chosen to differ in how much of the answer can be copied from the prompt:

  | class | source | share of the answer's word 4-grams found in the prompt |
  |---|---|---|
  | code_edit | HumanEval: add type hints and a docstring | 82% |
  | doc_qa | SQuAD: quote the supporting sentence, then answer | 50% |
  | math | GSM8K: solve step by step | 5% |
  | open_chat | Dolly: creative writing, brainstorming, open questions | 2% |

- **Load:** closed loop. C clients each send their next request when the last one finishes, at
  C = 1, 2, 4, 8, 16, 32. Same prompts for every method; 2 repeats; 8,704 requests, none failed.

## Result 1: the break-even point depends on the workload

Throughput relative to `off`, at C=2 and C=32 (the full table is in `FINDINGS.md`):

| class | C=2 | C=32 | speculation stops paying |
|---|---|---|---|
| code_edit | suffix 3.50×, ngram 2.92×, draft 2.41× | suffix 1.59×, ngram 1.58×, draft 1.41× | not within C ≤ 32 |
| doc_qa | suffix 1.98×, ngram 1.94×, draft 1.87× | draft 1.06×, ngram 1.04×, suffix 0.90× | around C=32 |
| math | draft 2.15×, ngram 1.35× | draft 1.33×, ngram 0.76× | ngram and suffix after C=8 |
| open_chat | draft 1.70×, ngram 1.17× | all below 1.0× | ngram and suffix after C=4, draft after C=16 |

![speedup by class](results/kaggle/specrouter-full/results/full-20261222-142435/speedup.png)

- Copying methods (n-gram, suffix) are the best choice when the answer repeats the prompt, and actively harmful
  under load when it does not: at C=32 they run math and open chat at 0.4-0.8× of `off`.
- The draft model is the safest single choice: it helps every class up to C=16 and three of four at C=32.
- Every method's advantage shrinks as load rises, because the GPU's spare compute is what speculation spends.

## A measurement trap: the single-request baseline

At one request at a time, `off` first ran at 110 ms per token, against 33 ms with two requests and 17-20 ms
for every speculative server with one request. Taken at face value, that showed 4-11× speedups at C=1.
A speedup with 2% draft acceptance (n-gram on open chat showed 3.7×) cannot be real, so the row was set
aside and re-measured on a fresh machine with GPU clocks logged every second.

The stall did not come back (35-37 ms per token), and the clock log showed why single-request numbers on
a T4 are fragile: decoding one request kept the GPU at 100% and about 68 W against its 70 W cap, and as it
heated to 80 °C its core clock fell from 1245 to 450 MHz, taking per-token time from 27 to 40 ms with it.
A smaller single-request penalty remained, which only turning off vLLM's async scheduling removed, so the
re-measured C=1 speedups (suffix 4.8× on code edits, draft 1.8× on open chat) are upper bounds.

Lessons: sanity-check the baseline, not just the treatment; and on passively cooled GPUs, log clocks.

## Result 2: a router, offline

The router classifies each prompt with a few rules (code fence or `def`; long text that mentions a
passage; numbers plus math words; otherwise chat), then picks the method that was fastest for that class
at the current load. Estimated on an even mix of the four classes, against the best single method (draft):

| C | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| router vs draft | +15.2% | +15.8% | +12.1% | +7.0% | +3.9% |

This is an estimate from single-class measurements, not a measurement of mixed traffic.

**How good does the classifier need to be?** On 600 held-out prompts it labels 97.7% correctly with the
benchmark's wording and 78.8% with different wording. What matters for speed is whether a request reaches
the right *method*: math and open chat both go to the draft model, so confusing them costs nothing.
By that measure the different-wording set still routes 86.3% correctly at low load and 100% at C ≥ 16.

## Result 3: the router, live

Five setups, each two servers (one per T4) behind the same proxy, with the same shuffled mix of all four
classes at total concurrency 4-64: router (draft + suffix), the same pair with class-blind balancing,
draft ×2, suffix ×2 and off ×2. Three repeats, 11,520 requests, none failed.

![live throughput vs off](results/kaggle/specrouter-live/results/live-20261222-200913/live_speedup.png)

| total C | router | draft ×2 (best fixed) | gain | class-blind pair |
|---|---|---|---|---|
| 4 | 222 tok/s | 228 | -2.5% | 191 |
| 8 | 347 | 338 | +2.8% | 295 |
| 16 | 608 | 576 | +5.5% | 475 |
| 32 | 902 | 860 | +4.9% | 678 |
| 64 | 1191 | 1156 | +3.0% | 863 |

The router won from C=8 up, but by 3-5.5%, and only at C=8 and 16 was the gap larger than the spread
between repeats. The offline estimate had promised 7-16%. The gap is the estimate's own assumption: it
priced each class at the speed it reached when a server ran nothing else. Live, a server runs a mix, and
both methods accepted fewer tokens than they had on their best class alone (suffix 27-39%, draft 58-61%
against 64-72% for draft ×2).

What did hold up is that **the classifier is the useful part**. The same two servers, balanced by load
alone, were 17-38% slower than the router, and from C=32 slower than running no speculation at all,
because they sent open chat to suffix decoding, which drafts badly there and slows down under load.

So the honest result: one router over two methods beat two copies of the best method by a few percent,
with lower time to first token. A bigger gain needs either more methods to route between or per-request
acceptance feedback instead of a fixed rate table.

## Result 4: does the break-even point move with model size?

Qwen2.5-7B-Instruct, split across both T4s with tensor parallelism. The 0.5B draft model could not be
used (vLLM refuses a draft with a different vocabulary size: 152,064 vs 151,936), so this compares the
prompt-copying methods only.

| suffix decoding | stops paying after C (3B) | (7B) | speedup at C=2 (3B) | (7B) |
|---|---|---|---|---|
| code_edit | never (to 32) | never (to 32) | 3.50× | 2.41× |
| doc_qa | 16 | 16 | 1.98× | 1.78× |
| math | 8 | 4 | 1.31× | 1.29× |
| open_chat | 4 | 2 | 1.05× | 1.00× |

The bigger model gained less and broke even sooner, for two different reasons. On code, 7B copied less of
the prompt: suffix acceptance fell from 0.53 to 0.33. On math and open chat, acceptance and the C=2 speedup
matched 3B, but the gain fell away faster as load rose, which points at the price of a verification step. Split over two T4s on PCIe, the 7B model decodes
about as fast per token as 3B did on one GPU, and each speculative step adds cross-GPU traffic. "Speculation
pays more on bigger models" assumes the target step gets expensive; on cheap GPUs with tensor parallelism it
does not. I have not isolated this (a 7B run on one larger GPU would), so treat it as the likely explanation.

The single-request stall came back on this setup too, and the flag that cured it on 3B did not, so the 7B
numbers start at C=2.

## Limitations

- One GPU type (T4) and one vLLM version. Absolute speeds are low (vLLM 0.35.0 runs Qwen2.5 through its
  Transformers backend on this GPU), so the ratios are the result, not the tokens per second.
- 16-32 requests per cell and 2 repeats: differences under about 10% are within noise.
- Greedy decoding only. About 91% of answers were identical to `off` (fp16 numerics and batching).
- The classifier rules were written against this benchmark; the held-out test shows where they break.

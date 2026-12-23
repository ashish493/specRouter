# Run report: smoke-20261222-132432

- model: `Qwen/Qwen2.5-1.5B-Instruct`, draft: `Qwen/Qwen2.5-0.5B-Instruct`
- vLLM: 0.35.0, torch: 2.14.0+cu130, GPU: 0, Tesla T4, 0 MiB, 15360 MiB
1, Tesla T4, 0 MiB, 15360 MiB
- max_tokens: 128, repeats: 1

Requests: 128 sent, 0 failed.

## Break-even (throughput vs `off`)

`faster through C` = every level from 1 up to C beat `off`.

| method | class | faster through C | faster at | not faster at | best speedup | at C |
|---|---|---|---|---|---|---|
| draft | code_edit | 4 | 1, 4 | - | 1.55× | 1 |
| draft | open_chat | - | - | 1, 4 | 0.91× | 1 |
| ngram | code_edit | 4 | 1, 4 | - | 2.22× | 1 |
| ngram | open_chat | 1 | 1 | 4 | 1.07× | 1 |
| suffix | code_edit | 4 | 1, 4 | - | 2.31× | 1 |
| suffix | open_chat | 1 | 1 | 4 | 1.04× | 1 |

## Speedup table

| method | class | C | throughput × | per-token × | acceptance |
|---|---|---|---|---|---|
| draft | code_edit | 1 | 1.55 | 1.70 | 0.90 |
| draft | code_edit | 4 | 1.14 | 1.31 | 0.81 |
| draft | open_chat | 1 | 0.91 | 0.96 | 0.39 |
| draft | open_chat | 4 | 0.81 | 0.82 | 0.40 |
| ngram | code_edit | 1 | 2.22 | 3.05 | 0.37 |
| ngram | code_edit | 4 | 1.10 | 1.28 | 0.20 |
| ngram | open_chat | 1 | 1.07 | 1.00 | 0.03 |
| ngram | open_chat | 4 | 0.79 | 0.77 | 0.00 |
| suffix | code_edit | 1 | 2.31 | 2.54 | 0.25 |
| suffix | code_edit | 4 | 1.08 | 1.23 | 0.15 |
| suffix | open_chat | 1 | 1.04 | 0.95 | 0.02 |
| suffix | open_chat | 4 | 0.72 | 0.71 | 0.01 |

## Output match with `off` (greedy decoding should give identical text)

- draft: 90.6% identical
- ngram: 96.9% identical
- suffix: 87.5% identical

Small mismatches can come from fp16 numerics and batching; large ones need a look.

## How much of the output is copied from the prompt (word 4-grams, `off` outputs)

- code_edit: 53%
- open_chat: 4%

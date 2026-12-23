# Run report: full-20261222-142435

- model: `Qwen/Qwen2.5-3B-Instruct`, draft: `Qwen/Qwen2.5-0.5B-Instruct`
- vLLM: 0.35.0, torch: 2.14.0+cu130, GPU: 0, Tesla T4, 0 MiB, 15360 MiB
1, Tesla T4, 0 MiB, 15360 MiB
- max_tokens: 256, repeats: 2

> Concurrency 1 left out by hand (`--exclude-c`): those cells are not in any table or chart below.

Requests: 8192 sent, 0 failed.

## Break-even (throughput vs `off`)

`faster through C` = every level from 1 up to C beat `off`.

| method | class | faster through C | faster at | not faster at | best speedup | at C |
|---|---|---|---|---|---|---|
| draft | code_edit | 32 | 2, 4, 8, 16, 32 | - | 2.41× | 2 |
| draft | doc_qa | 32 | 2, 4, 8, 16, 32 | - | 1.87× | 2 |
| draft | math | 32 | 2, 4, 8, 16, 32 | - | 2.15× | 2 |
| draft | open_chat | 16 | 2, 4, 8, 16 | 32 | 1.70× | 2 |
| ngram | code_edit | 32 | 2, 4, 8, 16, 32 | - | 2.92× | 2 |
| ngram | doc_qa | 32 | 2, 4, 8, 16, 32 | - | 1.94× | 2 |
| ngram | math | 8 | 2, 4, 8 | 16, 32 | 1.35× | 2 |
| ngram | open_chat | 4 | 2, 4 | 8, 16, 32 | 1.17× | 2 |
| suffix | code_edit | 32 | 2, 4, 8, 16, 32 | - | 3.50× | 2 |
| suffix | doc_qa | 16 | 2, 4, 8, 16 | 32 | 1.98× | 2 |
| suffix | math | 8 | 2, 4, 8 | 16, 32 | 1.34× | 4 |
| suffix | open_chat | 4 | 2, 4 | 8, 16, 32 | 1.07× | 4 |

## Speedup table

| method | class | C | throughput × | per-token × | acceptance |
|---|---|---|---|---|---|
| draft | code_edit | 2 | 2.41 | 2.48 | 0.96 |
| draft | code_edit | 4 | 2.32 | 2.11 | 0.96 |
| draft | code_edit | 8 | 1.87 | 1.91 | 0.96 |
| draft | code_edit | 16 | 1.54 | 1.58 | 0.96 |
| draft | code_edit | 32 | 1.41 | 1.44 | 0.96 |
| draft | doc_qa | 2 | 1.87 | 2.01 | 0.72 |
| draft | doc_qa | 4 | 1.66 | 1.58 | 0.69 |
| draft | doc_qa | 8 | 1.32 | 1.46 | 0.68 |
| draft | doc_qa | 16 | 1.22 | 1.24 | 0.70 |
| draft | doc_qa | 32 | 1.06 | 1.16 | 0.70 |
| draft | math | 2 | 2.15 | 2.17 | 0.78 |
| draft | math | 4 | 2.14 | 1.98 | 0.80 |
| draft | math | 8 | 1.81 | 1.88 | 0.80 |
| draft | math | 16 | 1.46 | 1.52 | 0.80 |
| draft | math | 32 | 1.33 | 1.34 | 0.80 |
| draft | open_chat | 2 | 1.70 | 1.47 | 0.44 |
| draft | open_chat | 4 | 1.69 | 1.35 | 0.44 |
| draft | open_chat | 8 | 1.37 | 1.26 | 0.45 |
| draft | open_chat | 16 | 1.07 | 1.06 | 0.45 |
| draft | open_chat | 32 | 0.97 | 0.93 | 0.45 |
| ngram | code_edit | 2 | 2.92 | 3.03 | 0.59 |
| ngram | code_edit | 4 | 2.76 | 2.60 | 0.60 |
| ngram | code_edit | 8 | 2.17 | 2.31 | 0.59 |
| ngram | code_edit | 16 | 1.81 | 1.95 | 0.60 |
| ngram | code_edit | 32 | 1.58 | 1.64 | 0.59 |
| ngram | doc_qa | 2 | 1.94 | 1.92 | 0.28 |
| ngram | doc_qa | 4 | 1.67 | 1.54 | 0.27 |
| ngram | doc_qa | 8 | 1.35 | 1.34 | 0.26 |
| ngram | doc_qa | 16 | 1.23 | 1.18 | 0.27 |
| ngram | doc_qa | 32 | 1.04 | 1.07 | 0.27 |
| ngram | math | 2 | 1.35 | 1.31 | 0.11 |
| ngram | math | 4 | 1.25 | 1.10 | 0.11 |
| ngram | math | 8 | 1.07 | 1.00 | 0.11 |
| ngram | math | 16 | 0.85 | 0.83 | 0.11 |
| ngram | math | 32 | 0.76 | 0.72 | 0.11 |
| ngram | open_chat | 2 | 1.17 | 0.99 | 0.02 |
| ngram | open_chat | 4 | 1.09 | 0.82 | 0.02 |
| ngram | open_chat | 8 | 0.90 | 0.78 | 0.02 |
| ngram | open_chat | 16 | 0.69 | 0.62 | 0.02 |
| ngram | open_chat | 32 | 0.59 | 0.53 | 0.02 |
| suffix | code_edit | 2 | 3.50 | 3.69 | 0.53 |
| suffix | code_edit | 4 | 3.44 | 3.50 | 0.54 |
| suffix | code_edit | 8 | 2.57 | 2.94 | 0.52 |
| suffix | code_edit | 16 | 1.92 | 2.15 | 0.53 |
| suffix | code_edit | 32 | 1.59 | 1.71 | 0.53 |
| suffix | doc_qa | 2 | 1.98 | 1.96 | 0.21 |
| suffix | doc_qa | 4 | 1.80 | 1.73 | 0.20 |
| suffix | doc_qa | 8 | 1.40 | 1.41 | 0.20 |
| suffix | doc_qa | 16 | 1.16 | 1.13 | 0.21 |
| suffix | doc_qa | 32 | 0.90 | 0.94 | 0.21 |
| suffix | math | 2 | 1.31 | 1.26 | 0.09 |
| suffix | math | 4 | 1.34 | 1.18 | 0.09 |
| suffix | math | 8 | 1.04 | 0.98 | 0.09 |
| suffix | math | 16 | 0.73 | 0.69 | 0.09 |
| suffix | math | 32 | 0.59 | 0.54 | 0.09 |
| suffix | open_chat | 2 | 1.05 | 0.86 | 0.02 |
| suffix | open_chat | 4 | 1.07 | 0.80 | 0.02 |
| suffix | open_chat | 8 | 0.79 | 0.68 | 0.02 |
| suffix | open_chat | 16 | 0.52 | 0.46 | 0.02 |
| suffix | open_chat | 32 | 0.41 | 0.36 | 0.02 |

## Output match with `off` (greedy decoding should give identical text)

- draft: 91.8% identical
- ngram: 91.2% identical
- suffix: 90.8% identical

Small mismatches can come from fp16 numerics and batching; large ones need a look.

## How much of the output is copied from the prompt (word 4-grams, `off` outputs)

- code_edit: 82%
- doc_qa: 50%
- math: 5%
- open_chat: 2%

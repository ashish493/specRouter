# Run report: full7b-20261222-203021

- model: `Qwen/Qwen2.5-7B-Instruct`, draft: `Qwen/Qwen2.5-0.5B-Instruct`
- vLLM: 0.35.0, torch: 2.14.0+cu130, GPU: 0, Tesla T4, 0 MiB, 15360 MiB
1, Tesla T4, 0 MiB, 15360 MiB
- max_tokens: 256, repeats: 2

> Concurrency 1 left out by hand (`--exclude-c`): those cells are not in any table or chart below.

Requests: 8192 sent, 0 failed.

## Break-even (throughput vs `off`)

`faster through C` = every level from 1 up to C beat `off`.

| method | class | faster through C | faster at | not faster at | best speedup | at C |
|---|---|---|---|---|---|---|
| ngram | code_edit | 32 | 2, 4, 8, 16, 32 | - | 2.34× | 4 |
| ngram | doc_qa | 32 | 2, 4, 8, 16, 32 | - | 1.76× | 16 |
| ngram | math | 4 | 2, 4 | 8, 16, 32 | 1.35× | 2 |
| ngram | open_chat | 2 | 2 | 4, 8, 16, 32 | 1.15× | 2 |
| off_noasync | code_edit | - | 4 | 2, 8, 16, 32 | 1.06× | 4 |
| off_noasync | doc_qa | - | 16 | 2, 4, 8, 32 | 1.03× | 16 |
| off_noasync | math | - | 4 | 2, 8, 16, 32 | 1.02× | 4 |
| off_noasync | open_chat | - | 4 | 2, 8, 16, 32 | 1.05× | 4 |
| suffix | code_edit | 32 | 2, 4, 8, 16, 32 | - | 2.79× | 4 |
| suffix | doc_qa | 16 | 2, 4, 8, 16 | 32 | 1.78× | 2 |
| suffix | math | 4 | 2, 4 | 8, 16, 32 | 1.38× | 4 |
| suffix | open_chat | 2 | 2 | 4, 8, 16, 32 | 1.00× | 2 |

## Speedup table

| method | class | C | throughput × | per-token × | acceptance |
|---|---|---|---|---|---|
| ngram | code_edit | 2 | 2.29 | 2.47 | 0.41 |
| ngram | code_edit | 4 | 2.34 | 2.17 | 0.42 |
| ngram | code_edit | 8 | 1.62 | 1.80 | 0.39 |
| ngram | code_edit | 16 | 1.58 | 1.64 | 0.42 |
| ngram | code_edit | 32 | 1.30 | 1.41 | 0.41 |
| ngram | doc_qa | 2 | 1.71 | 1.84 | 0.29 |
| ngram | doc_qa | 4 | 1.39 | 1.43 | 0.27 |
| ngram | doc_qa | 8 | 1.56 | 1.38 | 0.27 |
| ngram | doc_qa | 16 | 1.76 | 1.23 | 0.30 |
| ngram | doc_qa | 32 | 1.09 | 1.04 | 0.28 |
| ngram | math | 2 | 1.35 | 1.32 | 0.12 |
| ngram | math | 4 | 1.28 | 1.07 | 0.12 |
| ngram | math | 8 | 0.99 | 0.98 | 0.11 |
| ngram | math | 16 | 0.92 | 0.90 | 0.12 |
| ngram | math | 32 | 0.76 | 0.73 | 0.11 |
| ngram | open_chat | 2 | 1.15 | 0.94 | 0.02 |
| ngram | open_chat | 4 | 0.94 | 0.78 | 0.02 |
| ngram | open_chat | 8 | 0.77 | 0.73 | 0.02 |
| ngram | open_chat | 16 | 0.68 | 0.64 | 0.02 |
| ngram | open_chat | 32 | 0.57 | 0.53 | 0.02 |
| off_noasync | code_edit | 2 | 0.97 | 0.95 | - |
| off_noasync | code_edit | 4 | 1.06 | 0.96 | - |
| off_noasync | code_edit | 8 | 0.96 | 0.95 | - |
| off_noasync | code_edit | 16 | 0.98 | 0.95 | - |
| off_noasync | code_edit | 32 | 0.97 | 0.95 | - |
| off_noasync | doc_qa | 2 | 0.97 | 0.94 | - |
| off_noasync | doc_qa | 4 | 0.97 | 0.96 | - |
| off_noasync | doc_qa | 8 | 1.00 | 0.96 | - |
| off_noasync | doc_qa | 16 | 1.03 | 0.94 | - |
| off_noasync | doc_qa | 32 | 0.97 | 0.93 | - |
| off_noasync | math | 2 | 0.97 | 0.96 | - |
| off_noasync | math | 4 | 1.02 | 0.96 | - |
| off_noasync | math | 8 | 0.95 | 0.95 | - |
| off_noasync | math | 16 | 0.97 | 0.96 | - |
| off_noasync | math | 32 | 0.95 | 0.94 | - |
| off_noasync | open_chat | 2 | 1.00 | 0.95 | - |
| off_noasync | open_chat | 4 | 1.05 | 0.95 | - |
| off_noasync | open_chat | 8 | 0.96 | 0.95 | - |
| off_noasync | open_chat | 16 | 0.97 | 0.96 | - |
| off_noasync | open_chat | 32 | 0.96 | 0.96 | - |
| suffix | code_edit | 2 | 2.41 | 2.51 | 0.33 |
| suffix | code_edit | 4 | 2.79 | 2.83 | 0.35 |
| suffix | code_edit | 8 | 1.78 | 2.04 | 0.32 |
| suffix | code_edit | 16 | 1.53 | 1.60 | 0.35 |
| suffix | code_edit | 32 | 1.14 | 1.29 | 0.34 |
| suffix | doc_qa | 2 | 1.78 | 1.89 | 0.23 |
| suffix | doc_qa | 4 | 1.55 | 1.70 | 0.21 |
| suffix | doc_qa | 8 | 1.60 | 1.48 | 0.21 |
| suffix | doc_qa | 16 | 1.73 | 1.16 | 0.24 |
| suffix | doc_qa | 32 | 0.93 | 0.88 | 0.22 |
| suffix | math | 2 | 1.29 | 1.27 | 0.10 |
| suffix | math | 4 | 1.38 | 1.17 | 0.09 |
| suffix | math | 8 | 0.97 | 0.99 | 0.09 |
| suffix | math | 16 | 0.76 | 0.72 | 0.09 |
| suffix | math | 32 | 0.56 | 0.53 | 0.09 |
| suffix | open_chat | 2 | 1.00 | 0.80 | 0.02 |
| suffix | open_chat | 4 | 0.91 | 0.76 | 0.02 |
| suffix | open_chat | 8 | 0.70 | 0.65 | 0.02 |
| suffix | open_chat | 16 | 0.51 | 0.46 | 0.02 |
| suffix | open_chat | 32 | 0.37 | 0.34 | 0.02 |

## Output match with `off` (greedy decoding should give identical text)

- ngram: 93.8% identical
- off_noasync: 94.1% identical
- suffix: 92.1% identical

Small mismatches can come from fp16 numerics and batching; large ones need a look.

## How much of the output is copied from the prompt (word 4-grams, `off` outputs)

- code_edit: 67%
- doc_qa: 51%
- math: 5%
- open_chat: 2%

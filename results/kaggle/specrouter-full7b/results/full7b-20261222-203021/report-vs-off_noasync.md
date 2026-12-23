# Run report: full7b-20261222-203021 (baseline `off_noasync`)

- model: `Qwen/Qwen2.5-7B-Instruct`, draft: `Qwen/Qwen2.5-0.5B-Instruct`
- vLLM: 0.35.0, torch: 2.14.0+cu130, GPU: 0, Tesla T4, 0 MiB, 15360 MiB
1, Tesla T4, 0 MiB, 15360 MiB
- max_tokens: 256, repeats: 2

Requests: 8704 sent, 0 failed.

## Break-even (throughput vs `off_noasync`)

`faster through C` = every level from 1 up to C beat `off_noasync`.

| method | class | faster through C | faster at | not faster at | best speedup | at C |
|---|---|---|---|---|---|---|
| ngram | code_edit | 32 | 1, 2, 4, 8, 16, 32 | - | 4.28× | 1 |
| ngram | doc_qa | 32 | 1, 2, 4, 8, 16, 32 | - | 3.42× | 1 |
| ngram | math | 8 | 1, 2, 4, 8 | 16, 32 | 2.24× | 1 |
| ngram | open_chat | 2 | 1, 2 | 4, 8, 16, 32 | 1.75× | 1 |
| off | code_edit | - | 2, 8, 16, 32 | 1, 4 | 1.04× | 8 |
| off | doc_qa | - | 2, 4, 8, 32 | 1, 16 | 1.03× | 32 |
| off | math | - | 2, 8, 16, 32 | 1, 4 | 1.05× | 32 |
| off | open_chat | - | 2, 8, 16, 32 | 1, 4 | 1.04× | 32 |
| suffix | code_edit | 32 | 1, 2, 4, 8, 16, 32 | - | 5.62× | 1 |
| suffix | doc_qa | 16 | 1, 2, 4, 8, 16 | 32 | 4.06× | 1 |
| suffix | math | 8 | 1, 2, 4, 8 | 16, 32 | 2.54× | 1 |
| suffix | open_chat | 2 | 1, 2 | 4, 8, 16, 32 | 1.80× | 1 |

## Speedup table

| method | class | C | throughput × | per-token × | acceptance |
|---|---|---|---|---|---|
| ngram | code_edit | 1 | 4.28 | 4.71 | 0.43 |
| ngram | code_edit | 2 | 2.37 | 2.59 | 0.41 |
| ngram | code_edit | 4 | 2.21 | 2.26 | 0.42 |
| ngram | code_edit | 8 | 1.70 | 1.90 | 0.39 |
| ngram | code_edit | 16 | 1.61 | 1.72 | 0.42 |
| ngram | code_edit | 32 | 1.34 | 1.48 | 0.41 |
| ngram | doc_qa | 1 | 3.42 | 3.87 | 0.30 |
| ngram | doc_qa | 2 | 1.75 | 1.96 | 0.29 |
| ngram | doc_qa | 4 | 1.43 | 1.49 | 0.27 |
| ngram | doc_qa | 8 | 1.57 | 1.45 | 0.27 |
| ngram | doc_qa | 16 | 1.70 | 1.31 | 0.30 |
| ngram | doc_qa | 32 | 1.12 | 1.11 | 0.28 |
| ngram | math | 1 | 2.24 | 2.22 | 0.11 |
| ngram | math | 2 | 1.39 | 1.38 | 0.12 |
| ngram | math | 4 | 1.25 | 1.11 | 0.12 |
| ngram | math | 8 | 1.04 | 1.04 | 0.11 |
| ngram | math | 16 | 0.95 | 0.94 | 0.12 |
| ngram | math | 32 | 0.80 | 0.78 | 0.11 |
| ngram | open_chat | 1 | 1.75 | 1.69 | 0.02 |
| ngram | open_chat | 2 | 1.15 | 0.98 | 0.02 |
| ngram | open_chat | 4 | 0.90 | 0.82 | 0.02 |
| ngram | open_chat | 8 | 0.80 | 0.77 | 0.02 |
| ngram | open_chat | 16 | 0.70 | 0.67 | 0.02 |
| ngram | open_chat | 32 | 0.59 | 0.56 | 0.02 |
| off | code_edit | 1 | 0.89 | 0.87 | - |
| off | code_edit | 2 | 1.04 | 1.05 | - |
| off | code_edit | 4 | 0.94 | 1.04 | - |
| off | code_edit | 8 | 1.04 | 1.06 | - |
| off | code_edit | 16 | 1.02 | 1.05 | - |
| off | code_edit | 32 | 1.03 | 1.05 | - |
| off | doc_qa | 1 | 0.81 | 0.82 | - |
| off | doc_qa | 2 | 1.03 | 1.06 | - |
| off | doc_qa | 4 | 1.03 | 1.04 | - |
| off | doc_qa | 8 | 1.00 | 1.04 | - |
| off | doc_qa | 16 | 0.97 | 1.06 | - |
| off | doc_qa | 32 | 1.03 | 1.08 | - |
| off | math | 1 | 0.84 | 0.85 | - |
| off | math | 2 | 1.03 | 1.04 | - |
| off | math | 4 | 0.98 | 1.04 | - |
| off | math | 8 | 1.05 | 1.06 | - |
| off | math | 16 | 1.03 | 1.04 | - |
| off | math | 32 | 1.05 | 1.06 | - |
| off | open_chat | 1 | 0.82 | 0.82 | - |
| off | open_chat | 2 | 1.00 | 1.05 | - |
| off | open_chat | 4 | 0.95 | 1.06 | - |
| off | open_chat | 8 | 1.04 | 1.05 | - |
| off | open_chat | 16 | 1.03 | 1.04 | - |
| off | open_chat | 32 | 1.04 | 1.05 | - |
| suffix | code_edit | 1 | 5.62 | 6.55 | 0.36 |
| suffix | code_edit | 2 | 2.50 | 2.63 | 0.33 |
| suffix | code_edit | 4 | 2.63 | 2.94 | 0.35 |
| suffix | code_edit | 8 | 1.86 | 2.16 | 0.32 |
| suffix | code_edit | 16 | 1.56 | 1.68 | 0.35 |
| suffix | code_edit | 32 | 1.17 | 1.35 | 0.34 |
| suffix | doc_qa | 1 | 4.06 | 4.80 | 0.23 |
| suffix | doc_qa | 2 | 1.83 | 2.01 | 0.23 |
| suffix | doc_qa | 4 | 1.59 | 1.78 | 0.21 |
| suffix | doc_qa | 8 | 1.61 | 1.55 | 0.21 |
| suffix | doc_qa | 16 | 1.67 | 1.23 | 0.24 |
| suffix | doc_qa | 32 | 0.96 | 0.95 | 0.22 |
| suffix | math | 1 | 2.54 | 2.55 | 0.09 |
| suffix | math | 2 | 1.33 | 1.33 | 0.10 |
| suffix | math | 4 | 1.35 | 1.22 | 0.09 |
| suffix | math | 8 | 1.02 | 1.05 | 0.09 |
| suffix | math | 16 | 0.78 | 0.75 | 0.09 |
| suffix | math | 32 | 0.58 | 0.56 | 0.09 |
| suffix | open_chat | 1 | 1.80 | 1.73 | 0.02 |
| suffix | open_chat | 2 | 1.00 | 0.84 | 0.02 |
| suffix | open_chat | 4 | 0.87 | 0.80 | 0.02 |
| suffix | open_chat | 8 | 0.72 | 0.69 | 0.02 |
| suffix | open_chat | 16 | 0.52 | 0.48 | 0.02 |
| suffix | open_chat | 32 | 0.39 | 0.35 | 0.02 |

## Output match with `off` (greedy decoding should give identical text)

- ngram: 93.8% identical
- off_noasync: 94.5% identical
- suffix: 92.0% identical

Small mismatches can come from fp16 numerics and batching; large ones need a look.

## How much of the output is copied from the prompt (word 4-grams, `off` outputs)

- code_edit: 67%
- doc_qa: 51%
- math: 5%
- open_chat: 2%

# Live router report: live-20261222-200913

- model `Qwen/Qwen2.5-3B-Instruct`, draft `Qwen/Qwen2.5-0.5B-Instruct`, max_tokens 256, repeats 3
- server flags: `--dtype half --max-model-len 4096 --gpu-memory-utilization 0.88 --generation-config vllm --max-num-batched-tokens 8192`
- traffic: equal shares of code_edit, doc_qa, math, open_chat, shuffled; same requests for every setup
- requests: 11520 sent, 0 failed

## Router vs best fixed setup

`clear` = the router's slowest repeat beat the best fixed setup's fastest repeat.

| C | router tok/s | best fixed | its tok/s | gain | clear | vs class-blind |
|---|---|---|---|---|---|---|
| 4 | 222.2 | draft ×2 | 227.9 | -2.5% | no | +16.6% |
| 8 | 347.4 | draft ×2 | 337.9 | +2.8% | yes | +17.7% |
| 16 | 608.0 | draft ×2 | 576.0 | +5.5% | yes | +28.0% |
| 32 | 902.1 | draft ×2 | 859.6 | +4.9% | no | +33.1% |
| 64 | 1191.1 | draft ×2 | 1156.3 | +3.0% | no | +38.0% |

## All setups

| setup | C | tok/s (min-max) | × off | tpot p50 ms | ttft p50 ms | e2e p95 s |
|---|---|---|---|---|---|---|
| draft + suffix, class-blind | 4 | 190.6 (186.4-196.2) | 1.59 | 17 | 181 | 8.2 |
| draft + suffix, class-blind | 8 | 295.2 (269.8-312.6) | 1.41 | 19 | 209 | 9.4 |
| draft + suffix, class-blind | 16 | 475.2 (464.4-494.6) | 1.20 | 23 | 248 | 11.2 |
| draft + suffix, class-blind | 32 | 677.6 (663.9-694.9) | 0.98 | 32 | 345 | 16.6 |
| draft + suffix, class-blind | 64 | 862.8 (860.6-866.3) | 0.81 | 50 | 555 | 27.4 |
| draft ×2 | 4 | 227.9 (224.9-230.5) | 1.90 | 15 | 195 | 5.7 |
| draft ×2 | 8 | 337.9 (336.5-339.3) | 1.61 | 18 | 241 | 6.7 |
| draft ×2 | 16 | 576.0 (558.6-588.9) | 1.46 | 21 | 290 | 8.5 |
| draft ×2 | 32 | 859.6 (838.3-898.3) | 1.24 | 29 | 392 | 11.2 |
| draft ×2 | 64 | 1156.3 (1144.4-1168.7) | 1.08 | 44 | 574 | 17.8 |
| off ×2 | 4 | 119.7 (113.5-123.4) | 1.00 | 31 | 125 | 8.4 |
| off ×2 | 8 | 209.7 (204.3-213.7) | 1.00 | 32 | 127 | 8.8 |
| off ×2 | 16 | 395.1 (391.9-397.9) | 1.00 | 35 | 134 | 9.3 |
| off ×2 | 32 | 692.9 (664.9-716.2) | 1.00 | 40 | 146 | 10.7 |
| off ×2 | 64 | 1067.2 (1032.9-1091.4) | 1.00 | 53 | 189 | 14.3 |
| router (draft + suffix) | 4 | 222.2 (221.4-223.7) | 1.86 | 16 | 148 | 6.6 |
| router (draft + suffix) | 8 | 347.4 (344.9-349.3) | 1.66 | 18 | 180 | 7.0 |
| router (draft + suffix) | 16 | 608.0 (590.7-619.6) | 1.54 | 21 | 235 | 8.8 |
| router (draft + suffix) | 32 | 902.1 (866.3-941.2) | 1.30 | 29 | 301 | 11.9 |
| router (draft + suffix) | 64 | 1191.1 (1159.0-1226.7) | 1.12 | 44 | 457 | 18.8 |
| suffix ×2 | 4 | 169.3 (167.1-171.5) | 1.41 | 20 | 122 | 9.5 |
| suffix ×2 | 8 | 256.1 (252.1-258.2) | 1.22 | 24 | 156 | 10.6 |
| suffix ×2 | 16 | 421.3 (408.2-433.6) | 1.07 | 30 | 187 | 13.3 |
| suffix ×2 | 32 | 558.7 (551.2-563.6) | 0.81 | 45 | 294 | 21.4 |
| suffix ×2 | 64 | 682.2 (666.9-694.2) | 0.64 | 75 | 495 | 36.4 |

## Where the router sent each class (all repeats)

- C=4: 0:draft: code_edit 1, doc_qa 9, math 27, open_chat 31; 1:suffix: code_edit 35, doc_qa 27, math 9, open_chat 5
- C=8: 0:draft: doc_qa 2, math 35, open_chat 35; 1:suffix: code_edit 36, doc_qa 31, math 2, open_chat 3
- C=16: 0:draft: doc_qa 1, math 59, open_chat 84; 1:suffix: code_edit 72, doc_qa 64, math 8
- C=32: 0:draft: doc_qa 6, math 125, open_chat 146; 1:suffix: code_edit 144, doc_qa 134, math 15, open_chat 6
- C=64: 0:draft: doc_qa 16, math 247, open_chat 297; 1:suffix: code_edit 288, doc_qa 256, math 36, open_chat 12

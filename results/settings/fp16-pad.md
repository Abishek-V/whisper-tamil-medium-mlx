Scored on 500 shared clips; WER/CER in % vs `normalized`, after cleanup.

| run | WER | CER | WER verbatim | raw WER | Δ WER vs fp16-stable (95% CI, by speaker) | loops | hangs | RTF | median s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16-stable | 57.94 | 25.46 | 54.46 | 57.91 | — | 2 | 0 | 0.206 | 0.91 | 2.93 |
| fp16-stable-pad | 57.61 | 25.16 | 54.28 | 57.57 | -0.34 [-1.18, +0.41] | 2 | 0 | 0.203 | 0.95 | 2.60 |

| run | <2 s | 2–5 s | 5–10 s | 10–20 s | 20–30 s |
|---|---|---|---|---|---|
| fp16-stable | 61.68 | 62.32 | 57.06 | 57.69 | 50.76 |
| fp16-stable-pad | 59.86 | 59.98 | 56.47 | 58.73 | 49.75 |

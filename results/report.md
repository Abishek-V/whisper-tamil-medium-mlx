# IndicVoices Tamil (validation) results

Clips in split: 5276; runs scored on 5276 (WER and CER leave out clips whose reference is empty). WER/CER in %, against the `normalized` reference unless marked verbatim. Outputs scored after the loop cleanup unless marked raw. Loop: a 1–4 word phrase repeated ≥4 times back to back (and not in the reference), or a window whose kept decode hit the token cap. Hang: one clip >10 s. Differences are computed before rounding; 95% intervals come from a paired bootstrap over speakers.

| run | WER | CER | WER verbatim | RTF | median s/clip | p95 s | max s | loops | hangs | MLX peak GB | weights GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16-stable | 59.38 | 26.07 | 56.08 | 0.197 | 0.93 | 2.54 | 5.3 | 19 | 0 | 2.24 | 1.53 |
| fp16-default | 61.24 | 28.86 | 58.16 | 0.667 | 1.02 | 19.55 | 29.6 | 144 | 840 | 2.24 | 1.53 |
| 8bit-stable | 59.35 | 26.02 | 56.04 | 0.162 | 0.78 | 1.98 | 4.0 | 18 | 0 | 1.53 | 0.82 |
| 4bit-stable | 60.46 | 26.84 | 56.92 | 0.127 | 0.62 | 1.51 | 3.1 | 29 | 0 | 1.15 | 0.44 |
| turbo-stable | 89.35 | 52.47 | 90.17 | 0.149 | 0.69 | 1.83 | 6.6 | 964 | 0 | 2.19 | 1.61 |

Without the cleanup (raw output): fp16-stable WER 59.49, CER 26.06, WER verbatim 56.19; fp16-default WER 61.33, CER 28.86, WER verbatim 58.25; 8bit-stable WER 59.45, CER 26.02, WER verbatim 56.16; 4bit-stable WER 60.79, CER 26.95, WER verbatim 57.26; turbo-stable WER 106.37, CER 59.82, WER verbatim 107.22.

## By scenario (WER / CER)

| run | Conversation (2990 clips, 24894 words) | Extempore (1999 clips, 37458 words) | Read (284 clips, 2822 words) |
|---|---|---|---|
| fp16-stable | 65.82 / 31.75 | 57.31 / 23.95 | 30.19 / 7.50 |
| fp16-default | 66.84 / 33.50 | 59.67 / 27.46 | 32.64 / 9.26 |
| 8bit-stable | 65.73 / 31.67 | 57.29 / 23.93 | 30.26 / 7.53 |
| 4bit-stable | 66.87 / 32.58 | 58.41 / 24.71 | 31.04 / 7.95 |
| turbo-stable | 92.05 / 56.40 | 87.79 / 51.03 | 86.18 / 39.24 |

## By clip duration (WER / CER)

| run | <2 s (1725 clips, 4374 words) | 2–5 s (1071 clips, 8506 words) | 5–10 s (1537 clips, 23842 words) | 10–20 s (851 clips, 24496 words) | 20–30 s (89 clips, 3956 words) |
|---|---|---|---|---|---|
| fp16-stable | 66.07 / 36.72 | 62.93 / 30.17 | 58.44 / 24.12 | 58.79 / 25.78 | 53.74 / 22.76 |
| fp16-default | 66.32 / 36.99 | 62.90 / 30.15 | 59.71 / 25.37 | 61.04 / 29.60 | 62.46 / 36.49 |
| 8bit-stable | 66.07 / 36.70 | 62.81 / 30.04 | 58.44 / 24.12 | 58.72 / 25.73 | 53.74 / 22.71 |
| 4bit-stable | 67.44 / 37.87 | 63.63 / 30.76 | 59.81 / 25.25 | 59.73 / 26.53 | 54.32 / 21.52 |
| turbo-stable | 102.45 / 85.47 | 90.83 / 54.26 | 88.44 / 46.20 | 87.16 / 51.51 | 90.72 / 66.66 |

## Output checks

| run | sub / del / ins | fallback clips | empty outputs | with digits | with Latin | other script | loops (repeat / cap) | capped decodes later retried |
|---|---|---|---|---|---|---|---|---|
| fp16-stable | 26356 / 11585 / 762 | 0 | 0 | 0 | 0 | 0 | 17 / 5 | 0 |
| fp16-default | 26071 / 13084 / 757 | 1007 | 0 | 2 | 0 | 0 | 14 / 133 | 171 |
| 8bit-stable | 26355 / 11560 / 763 | 0 | 0 | 0 | 0 | 0 | 16 / 5 | 0 |
| 4bit-stable | 26690 / 11957 / 755 | 0 | 0 | 0 | 0 | 0 | 22 / 19 | 0 |
| turbo-stable | 36185 / 20120 / 1927 | 0 | 269 | 217 | 345 | 323 | 646 / 886 | 0 |

## Gate (WER at most +0.5 points vs fp16-stable, no more loops or hangs)

| variant | WER diff (points) | 95% CI | loops fp16→q | hangs fp16→q | pass |
|---|---|---|---|---|---|
| 8bit-stable | -0.04 | [-0.08, +0.00] | 19→18 | 0→0 | yes |
| 4bit-stable | +1.07 | [+0.85, +1.27] | 19→29 | 0→0 | no |

## Against fp16-stable (paired bootstrap over speakers)

- fp16-default: +1.86 WER points, 95% CI [+1.48, +2.24]
- turbo-stable: +29.96 WER points, 95% CI [+28.78, +31.32]

Clips where turbo wrote only Tamil script (4504): turbo WER 88.11, fp16-stable 59.97 (+28.14 points, 95% CI [+27.15, +29.23]).

## PyTorch original vs MLX fp16 (500 clips, stratified sample)

| | WER | CER | loops | raw WER |
|---|---|---|---|---|
| PyTorch fp32 (transformers) | 57.96 | 25.43 | 2 | 57.93 |
| MLX fp16 (this conversion) | 57.94 | 25.46 | 2 | 57.91 |

Identical normalised outputs: 484 of 500. MLX − PyTorch: -0.02 WER points, 95% CI [-0.11, +0.06].

## Clips with an empty reference (not scored): what each run wrote

- fp16-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- fp16-default: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- 8bit-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- 4bit-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “இது”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “ஆஹ்”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “உம்ம்”
- turbo-stable: `3120c64d-d530-47c5-9470-0c1823d48a67_1_chunk_17.flac` → “நான் விடம் விடம்”; `989a5cea-8550-4064-a62d-688dafe4f064_1_chunk_7.flac` → “வா”; `41f198d9-5841-45b0-80fe-5240c91a4137_1_chunk_1.flac` → “நான் வார்க்கிறேன்”

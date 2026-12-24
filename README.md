# whisper-tamil-medium-mlx

Code behind [`abishek-v/whisper-tamil-medium-mlx`](https://huggingface.co/abishek-v/whisper-tamil-medium-mlx):
an MLX conversion of **[vasista22/whisper-tamil-medium](https://huggingface.co/vasista22/whisper-tamil-medium)**
by Vasista Sai Lodagala (Speech Lab, IIT Madras), for Apple Silicon, plus an
[8-bit version](https://huggingface.co/abishek-v/whisper-tamil-medium-mlx-8bit). The model is
theirs; this repo only converts it and benchmarks the conversion on Tamil speech released after
the model, so it can't have been trained on it.

<!-- RESULTS -->
## Results

AI4Bharat [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), Tamil validation
split: 5,276 clips, 8.26 hours,
553 speakers, released after the model, so it can't have been trained
on it. WER and CER in %, against the `normalized` reference. Real-time factor (processing time ÷
audio length) measured on an Apple M5 (24 GB).

| | WER | CER | WER (verbatim) | Real-time factor | Loops | Hangs | Weights |
|---|---|---|---|---|---|---|---|
| float16, recommended settings | 59.38 | 26.07 | 56.08 | 0.197 | 19 | 0 | 1.53 GB |
| float16, mlx-whisper's default decoding | 61.24 | 28.86 | 58.16 | 0.667 | 144 | 840 | 1.53 GB |
| 8-bit, recommended settings | 59.35 | 26.02 | 56.04 | 0.162 | 18 | 0 | 0.82 GB |
| 4-bit, recommended settings | 60.46 | 26.84 | 56.92 | 0.127 | 29 | 0 | 0.44 GB |
| whisper-large-v3-turbo, recommended settings | 89.35 | 52.47 | 90.17 | 0.149 | 964 | 0 | 1.61 GB |

The 8-bit and 4-bit versions had to meet a bar set before testing: at most +0.5 WER points against float16, and no more loops or hangs.

- 8-bit: -0.04 WER points against float16 (95% CI -0.08 to +0.00), loops 19 → 18, hangs 0 → 0: passed, released.
- 4-bit: +1.07 WER points against float16 (95% CI +0.85 to +1.27), loops 19 → 29, hangs 0 → 0: failed, not released.


The [model card](https://huggingface.co/abishek-v/whisper-tamil-medium-mlx) explains the
settings, the scoring and the weak spots. [`results/report.md`](results/report.md) has the
detailed tables (by scenario, by duration, output checks, the PyTorch parity check),
`results/summary.json` the same numbers as JSON, `results/numeric.json` the teacher-forced
check, and `results/settings/` the extra runs on the 500-clip sample.
<!-- /RESULTS -->

## What the conversion changes

Starting from `pytorch_model.bin` at commit
[`f50aae8`](https://huggingface.co/vasista22/whisper-tamil-medium/tree/f50aae83b70d1262635aabb869cb0a9ac0a3b8dd):

1. Parameter names: transformers' names → mlx-whisper's (which follow OpenAI's Whisper code).
2. The two encoder convolution weights: transposed from PyTorch `(out, in, k)` to MLX `(out, k, in)`.
3. float32 → float16 (the 8-bit and 4-bit versions are then quantised from the float16 one:
   every Linear and Embedding layer, group size 64).
4. `proj_out.weight` dropped: it is identical to the decoder's token embedding, which
   mlx-whisper reuses as the output layer (the script checks they are equal).
5. The encoder's trained position table is kept, stored as `encoder._positional_embedding`
   (float16, never quantised). mlx-whisper would otherwise use computed sinusoidal positions.
   `mlx_whisper.load_models.load_model` loads the stored table in their place.

Nothing else: same architecture, same tokenizer, no fine-tuning.

## Reproduce

Needs an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra convert          # transformers is only needed for convert/parity/numeric
uv run wtm convert               # downloads the original (~3 GB), writes models/whisper-tamil-medium-mlx
uv run wtm quantize --bits 8 --out models/whisper-tamil-medium-mlx-8bit
uv run wtm quantize --bits 4 --out models/whisper-tamil-medium-mlx-4bit
```

The benchmark uses the Tamil validation split of
[AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (gated: accept the
terms on Hugging Face and `hf auth login` first; 478 MB).

```sh
./scripts/run_all.sh             # every full run, then parity and numeric; resumable
./scripts/settings_test.sh       # the extra runs on the 500-clip sample (padding; turbo default)
uv run wtm score                 # results/summary.json and results/report.md
uv run wtm release               # renders the model cards into release/ and this README's results
uv run pytest -q
```

`run_all.sh` runs, one at a time: four 5,276-clip runs (on an M5: fp16 1 h 38 min, 8-bit 1 h
20 min, 4-bit 1 h 3 min, turbo 1 h 14 min), then `wtm parity` (the PyTorch original on
`results/sample500.txt`, 35 min) and `wtm numeric` (teacher-forced logits, PyTorch against each
MLX version on the same sample), and last the slowest run, fp16 with mlx-whisper's default
decoding (5 h 31 min).

`results/clips/*.jsonl` holds every clip's output, timing and decoder statistics, keyed by the
IndicVoices file name (no reference text, no audio). `uv run wtm score` rebuilds every table
from them and the IndicVoices references (download the gated dataset first).

## Credits and licences

- Model: [vasista22/whisper-tamil-medium](https://huggingface.co/vasista22/whisper-tamil-medium),
  Apache-2.0, by Vasista Sai Lodagala; training code at
  [vasistalodagala/whisper-finetune](https://github.com/vasistalodagala/whisper-finetune).
- Base model: [OpenAI Whisper](https://github.com/openai/whisper), Copyright (c) 2022 OpenAI,
  [MIT License](https://github.com/openai/whisper/blob/main/LICENSE).
- Runtime: [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) and
  [MLX](https://github.com/ml-explore/mlx) (MIT).
- Benchmark data: [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) by
  AI4Bharat, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Javed et al., 2024, *IndicVoices: Towards building an Inclusive
  Multilingual Speech Dataset for Indian Languages*).
- This code: Apache-2.0.

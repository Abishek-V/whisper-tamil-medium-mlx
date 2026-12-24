# whisper-tamil-medium-mlx

Code behind [`abishek-v/whisper-tamil-medium-mlx`](https://huggingface.co/abishek-v/whisper-tamil-medium-mlx):
an MLX conversion of **[vasista22/whisper-tamil-medium](https://huggingface.co/vasista22/whisper-tamil-medium)**
by Vasista Sai Lodagala (Speech Lab, IIT Madras), for Apple Silicon. The model is theirs; this
repo only converts it and benchmarks the conversion on Tamil speech it has never seen.

<!-- RESULTS -->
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
   `mlx_whisper.load_model` loads the stored table in their place.

Nothing else: same architecture, same tokenizer, no fine-tuning.

## Reproduce

Needs an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra convert          # torch + transformers are only needed for convert/parity/numeric
uv run wtm convert               # downloads the original (~3 GB), writes models/whisper-tamil-medium-mlx
uv run wtm quantize --bits 8 --out models/whisper-tamil-medium-mlx-8bit
uv run wtm quantize --bits 4 --out models/whisper-tamil-medium-mlx-4bit
```

The benchmark uses the Tamil validation split of
[AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (gated: accept the
terms on Hugging Face and `hf auth login` first; 455 MB).

```sh
./scripts/run_all.sh             # 5 runs x 5,276 clips, ~1–2 h each on an M5; resumable
uv run wtm parity                # the PyTorch original on results/sample500.txt
uv run wtm numeric               # teacher-forced logits: PyTorch vs each MLX version
uv run wtm score                 # results/summary.json and results/report.md
uv run pytest -q
```

`results/clips/*.jsonl` holds every clip's output, timing and decoder statistics, keyed by the
IndicVoices file name (no reference text, no audio). `uv run wtm score` rebuilds every table
from them.

## Credits and licences

- Model: [vasista22/whisper-tamil-medium](https://huggingface.co/vasista22/whisper-tamil-medium),
  Apache-2.0, by Vasista Sai Lodagala; training code at
  [vasistalodagala/whisper-finetune](https://github.com/vasistalodagala/whisper-finetune).
- Base model: [OpenAI Whisper](https://github.com/openai/whisper) (MIT).
- Runtime: [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) and
  [MLX](https://github.com/ml-explore/mlx) (MIT).
- Benchmark data: [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) by
  AI4Bharat, CC-BY-4.0 (Javed et al., 2024, *IndicVoices: Towards building an Inclusive
  Multilingual Speech Dataset for Indian Languages*).
- This code: Apache-2.0.

"""Run the original PyTorch checkpoint (transformers, float32) on a set of clips, with the same
decoding as the "stable" preset as far as transformers allows: greedy, one pass, timestamp
mode on, the same token cap. Output has the same JSON-lines layout as bench.run, so the same
scoring applies. Needs the `convert` extra (torch, transformers).

This answers "did the conversion change accuracy?". Differences mix three causes: float16 vs
float32 weights, the dropped encoder position table, and two decoder implementations.
Speeds are recorded but are not comparable with MLX (a different framework and device path).
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from whisper_tamil_mlx.convert import SOURCE
from whisper_tamil_mlx.data import SAMPLE_RATE, iter_clips
from whisper_tamil_mlx.decoding import clean_transcript, sample_len

SOURCE_REVISION = "f50aae83b70d1262635aabb869cb0a9ac0a3b8dd"  # pinned 2026-12-24
# vasista22's generation_config.json (transformers 4.27) has no language/task tables, which
# transformers 5 needs for language="ta". The base model's generation config supplies them,
# and its suppressed-token list is OpenAI's, the same one mlx-whisper applies by default.
BASE = "openai/whisper-medium"
BASE_REVISION = "abdf7c39ab9d0397620ccaea8974cc764cd0953e"  # pinned 2026-12-24


def run(ids: list[str], out: Path, device: str | None = None) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    source = snapshot_download(SOURCE, revision=SOURCE_REVISION,
                               allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
    processor = WhisperProcessor.from_pretrained(source)
    model = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    model.generation_config = GenerationConfig.from_pretrained(BASE, revision=BASE_REVISION)
    model = model.to(device).eval()

    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    out.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    n = 0
    with open(out, "a") as f:
        for clip in iter_clips(ids):
            if clip["id"] in done:
                continue
            seconds = len(clip["audio"]) / SAMPLE_RATE
            cap = sample_len(seconds)
            t0 = time.perf_counter()
            features = processor(clip["audio"], sampling_rate=SAMPLE_RATE,
                                 return_tensors="pt").input_features.to(device)
            with torch.no_grad():
                tokens = model.generate(
                    features, language="ta", task="transcribe", do_sample=False, num_beams=1,
                    return_timestamps=True, max_new_tokens=cap,
                )
            text = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
            elapsed = time.perf_counter() - t0
            # Sampled tokens: everything after the decoder prompt that is not EOT or padding.
            prompt = 4  # <|startoftranscript|><|ta|><|transcribe|> + first timestamp
            sampled = [t for t in tokens[0].tolist() if t not in (
                processor.tokenizer.eos_token_id, processor.tokenizer.pad_token_id)]
            n_sampled = max(0, len(sampled) - prompt + 1)
            record = {
                "id": clip["id"], "duration": round(seconds, 3), "seconds": round(elapsed, 4),
                "text_raw": text, "text": clean_transcript(text), "n_windows": 1,
                "decodes": [{"t": 0.0, "n": n_sampled, "cap": cap,
                             "hit_cap": n_sampled >= cap}],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} clips", flush=True)
    meta = {
        "model": f"{SOURCE}@{SOURCE_REVISION}", "framework": "transformers", "dtype": "float32",
        "generation_config": f"{BASE}@{BASE_REVISION}",
        "device": device, "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"), "clips": n,
        **{pkg: metadata.version(pkg) for pkg in ("torch", "transformers")},
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {n} clips to {out}", flush=True)

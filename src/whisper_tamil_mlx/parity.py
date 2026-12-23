"""Run the original PyTorch checkpoint (transformers, float32) on a set of clips, decoding as
closely to mlx-whisper's "stable" setting as transformers allows, and write the same JSON-lines
layout as bench.run so the same scoring applies. Needs the `convert` extra.

Matched on purpose:
- input: transformers gets mlx-whisper's own log-mel, exactly the frames transcribe() uses
  (speech frames only, which transformers then pads with 0.0 to 3,000 frames, as
  mlx-whisper does; or the whole 30 s when clips are padded to 30 s first);
- decoding: greedy, one pass, timestamps on, the same token cap per window, OpenAI's
  suppressed tokens and blank suppression (from openai/whisper-medium's generation config,
  because vasista22's has no language tables), the same no-speech rule.

Left different: float32 vs float16 weights; two implementations of the decoder loop and the
timestamp rules. The teacher-forced check (numeric.py) isolates the weights instead.
Speeds are recorded but are not comparable with MLX.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from whisper_tamil_mlx.convert import SOURCE
from whisper_tamil_mlx.data import SAMPLE_RATE, iter_clips
from whisper_tamil_mlx.decoding import clean_transcript, pad_audio, sample_len

SOURCE_REVISION = "f50aae83b70d1262635aabb869cb0a9ac0a3b8dd"  # pinned 2026-12-24
BASE = "openai/whisper-medium"
BASE_REVISION = "abdf7c39ab9d0397620ccaea8974cc764cd0953e"  # pinned 2026-12-24
PROMPT = 3  # <|startoftranscript|><|ta|><|transcribe|>


def mlx_features(audio: np.ndarray, pad: bool) -> np.ndarray:
    """The log-mel frames mlx_whisper.transcribe() feeds the model, as (80, frames)."""
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram

    audio = pad_audio(audio) if pad else audio
    mel = log_mel_spectrogram(audio, n_mels=80, padding=N_SAMPLES)
    content = mel.shape[0] - N_FRAMES
    return np.array(mel[:content]).T


def run(ids: list[str], out: Path, device: str | None = None, pad: bool = False) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import GenerationConfig, WhisperForConditionalGeneration

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    source = snapshot_download(SOURCE, revision=SOURCE_REVISION,
                               allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
    model = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    model.generation_config = GenerationConfig.from_pretrained(BASE, revision=BASE_REVISION)
    model = model.to(device).eval()
    from transformers import WhisperTokenizer

    tokenizer = WhisperTokenizer.from_pretrained(source)
    eos = tokenizer.eos_token_id

    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    out.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    n = 0
    with open(out, "a") as f:
        for clip in iter_clips([i for i in ids if i not in done]):
            seconds = len(clip["audio"]) / SAMPLE_RATE
            cap = sample_len(seconds)
            t0 = time.perf_counter()
            feats = torch.from_numpy(mlx_features(clip["audio"], pad)[None].copy()).to(device)
            with torch.no_grad():
                output = model.generate(
                    feats, language="ta", task="transcribe", do_sample=False, num_beams=1,
                    return_timestamps=True, max_new_tokens=cap, return_segments=True,
                    temperature=0.0, no_speech_threshold=0.6, logprob_threshold=-1.0,
                )
            sequence = output["sequences"][0].tolist()
            text = tokenizer.decode(sequence, skip_special_tokens=True).strip()
            elapsed = time.perf_counter() - t0
            # One decode per 30 s window; segments of the same window share its result.
            windows, seen = [], set()
            for seg in output["segments"][0]:
                res = seg["result"]
                key = id(res)
                if key in seen:
                    continue
                seen.add(key)
                toks = (res["sequences"] if isinstance(res, dict) else res).tolist()
                toks = toks[0] if toks and isinstance(toks[0], list) else toks
                ended = bool(toks) and toks[-1] == eos
                n_sampled = len(toks) - PROMPT - int(ended)
                windows.append({"t": 0.0, "n": n_sampled, "cap": cap, "hit_cap": not ended})
            record = {
                "id": clip["id"], "duration": round(seconds, 3), "seconds": round(elapsed, 4),
                "text_raw": text, "text": clean_transcript(text), "n_windows": len(windows),
                "decodes": windows,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} clips", flush=True)
    meta = {
        "model": f"{SOURCE}@{SOURCE_REVISION}", "framework": "transformers", "dtype": "float32",
        "generation_config": f"{BASE}@{BASE_REVISION}", "input": "mlx-whisper log-mel",
        "pad_to_30s": pad, "device": device, "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"), "clips": n,
        **{pkg: metadata.version(pkg) for pkg in ("torch", "transformers")},
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {n} clips to {out}", flush=True)

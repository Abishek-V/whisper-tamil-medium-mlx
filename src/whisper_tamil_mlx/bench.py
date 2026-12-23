"""Transcribe IndicVoices Tamil clips with an mlx-whisper model and write one JSON line per clip.

Runs are resumable: clips already in the output file are skipped, so an interrupted run picks
up where it stopped. Each run also writes `<out>.meta.json` with the model, settings, software
versions, timings and peak memory of every session that added to it.

Timing per clip covers the whole mlx_whisper.transcribe() call (log-mel, encoder, decoding,
fallbacks), not reading or decoding the FLAC. The model is loaded and warmed up first.
"""

from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from whisper_tamil_mlx.data import SAMPLE_RATE, iter_clips
from whisper_tamil_mlx.decoding import MAX_SAMPLE_LEN, clean_transcript, decode_options

LANGUAGE = "ta"
WARMUP_SECONDS = 1.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(model: str) -> Path:
    """A local folder as is, or the cached snapshot of an MLX repo (downloaded if needed)."""
    local = Path(model).expanduser()
    if local.is_dir():
        return local.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model))


def machine() -> dict:
    def sysctl(key: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return ""

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        **{pkg: metadata.version(pkg) for pkg in ("mlx", "mlx-whisper", "numpy")},
    }


def peak_memory() -> dict:
    import mlx.core as mx

    get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return {
        "mlx_peak_gb": round(get() / 1e9, 3),
        # macOS reports ru_maxrss in bytes.
        "process_max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3),
    }


class DecodeLog:
    """Wraps model.decode to record every decode mlx-whisper makes (fallbacks included)."""

    def __init__(self, model) -> None:
        from mlx_whisper.decoding import decode

        self.calls: list[dict] = []

        def logged(mel, options):
            result = decode(model, mel, options)
            for r in result if isinstance(result, list) else [result]:
                cap = options.sample_len or MAX_SAMPLE_LEN
                self.calls.append({
                    "t": options.temperature,
                    "n": len(r.tokens),
                    "cap": cap,
                    "hit_cap": len(r.tokens) >= cap,
                    "logp": round(r.avg_logprob, 4),
                    "cr": round(r.compression_ratio, 3),
                    "nsp": round(r.no_speech_prob, 4),
                })
            return result

        model.decode = logged  # instance attribute shadows Whisper.decode

    def take(self) -> list[dict]:
        calls, self.calls = self.calls, []
        return calls


def run(model: str, decode: str, out: Path, ids: list[str] | None = None,
        limit: int | None = None) -> None:
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.transcribe import ModelHolder

    path = resolve(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}

    started = datetime.now(UTC).isoformat(timespec="seconds")
    t_load = time.perf_counter()
    whisper = ModelHolder.get_model(str(path), mx.float16)
    log = DecodeLog(whisper)
    noise = np.random.default_rng(0).normal(0, 1e-3, int(WARMUP_SECONDS * SAMPLE_RATE))
    mlx_whisper.transcribe(noise.astype(np.float32), path_or_hf_repo=str(path),
                           language=LANGUAGE, verbose=None, **decode_options(decode, 1.0))
    log.take()
    load_seconds = time.perf_counter() - t_load

    n_new, audio_seconds, busy_seconds = 0, 0.0, 0.0
    with open(out, "a") as f:
        for clip in iter_clips(ids):
            if clip["id"] in done:
                continue
            if limit is not None and n_new >= limit:
                break
            seconds = len(clip["audio"]) / SAMPLE_RATE
            options = decode_options(decode, seconds)
            t0 = time.perf_counter()
            result = mlx_whisper.transcribe(clip["audio"], path_or_hf_repo=str(path),
                                            language=LANGUAGE, verbose=None, **options)
            elapsed = time.perf_counter() - t0
            raw = result["text"].strip()
            calls = log.take()
            record = {
                "id": clip["id"],
                "duration": round(seconds, 3),
                "seconds": round(elapsed, 4),
                "text_raw": raw,
                "text": clean_transcript(raw),
                # Each 30 s window's decodes start at temperature 0 (then fallbacks, if any).
                "n_windows": sum(1 for c in calls if c["t"] == 0.0),
                "decodes": calls,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            audio_seconds += seconds
            busy_seconds += elapsed
            if n_new % 100 == 0:
                print(f"{n_new} clips, RTF {busy_seconds / audio_seconds:.3f}", flush=True)

    meta_path = out.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta.update({
        "model": model,
        "model_path": str(path),
        "weights_sha256": sha256(path / "weights.safetensors"),
        "config": json.loads((path / "config.json").read_text()),
        "decode": decode,
        "decode_options_example_10s": decode_options(decode, 10.0),
        "language": LANGUAGE,
        "machine": machine(),
        "argv": sys.argv,
    })
    meta["sessions"].append({
        "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "load_and_warmup_seconds": round(load_seconds, 2),
        "clips": n_new,
        "audio_seconds": round(audio_seconds, 2),
        "transcribe_seconds": round(busy_seconds, 2),
        **peak_memory(),
    })
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"wrote {n_new} clips to {out}", flush=True)

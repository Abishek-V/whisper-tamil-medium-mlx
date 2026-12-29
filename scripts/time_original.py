"""Option B (2026-12-24 evening): time the PyTorch original fairly on the 500-clip sample.
Uses the committed parity.run() unchanged (same model, input, decoding). Adds what the first
parity run lacked: a warm-up in the same process before timing (as bench does for MLX), the GPU
to itself, and memory: MPS driver-allocated memory sampled after every generate() call (the MPS
caching allocator keeps its high-water mark, so the max is the peak) and the process max RSS."""
import gc
import json
import resource
import sys
import time
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration

from whisper_tamil_mlx import parity

ids = [l.strip() for l in open("results/sample500.txt") if l.strip()]
out = Path("results/timed/pytorch-fp32-sample500.jsonl")
warm = Path("results/timed/warmup.jsonl")
for p in (out, warm, out.with_suffix(".meta.json"), warm.with_suffix(".meta.json")):
    p.unlink(missing_ok=True)

mem = {"driver_max": 0, "current_max": 0}
_generate = WhisperForConditionalGeneration.generate
def generate(self, *a, **k):
    r = _generate(self, *a, **k)
    mem["driver_max"] = max(mem["driver_max"], torch.mps.driver_allocated_memory())
    mem["current_max"] = max(mem["current_max"], torch.mps.current_allocated_memory())
    return r
WhisperForConditionalGeneration.generate = generate

t = time.perf_counter()
parity.run(ids[:1], warm)  # warm-up: loads the model, compiles the MPS kernels; not timed
warmup_s = time.perf_counter() - t
gc.collect(); torch.mps.empty_cache()
mem.update(driver_max=0, current_max=0)

t = time.perf_counter()
parity.run(ids, out)       # the timed run, all 500 clips (the warm-up clip again, in its turn)
wall = time.perf_counter() - t
rows = [json.loads(l) for l in open(out)]
meta = json.loads(out.with_suffix(".meta.json").read_text())
meta.update({
    "purpose": "fair timing of the original, GPU to itself, warmed up",
    "warmup_seconds": round(warmup_s, 1), "wall_seconds_incl_model_load": round(wall, 1),
    "transcribe_seconds": round(sum(r["seconds"] for r in rows), 2),
    "audio_seconds": round(sum(r["duration"] for r in rows), 2),
    "mps_driver_allocated_max_gb": round(mem["driver_max"] / 1e9, 3),
    "mps_current_allocated_max_gb": round(mem["current_max"] / 1e9, 3),
    "process_max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3),
})
out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))

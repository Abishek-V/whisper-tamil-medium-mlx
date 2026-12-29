"""Summarise the timed comparison of the original and this conversion into results/timed/summary.json.

The two runs went back to back on the 500-clip sample, with the GPU to themselves:
  uv run python scripts/time_original.py   # the PyTorch original (transformers, fp32, MPS), warmed up
  uv run wtm bench --run fp16-stable --ids results/sample500.txt \
      --out results/timed/fp16-stable-sample500.jsonl
Accuracy is not rescored here: both runs reproduced their earlier transcripts exactly (the
original its parity run, the conversion its full run), so the parity numbers in
results/summary.json apply. This file only adds speed and memory.
"""

import json
import statistics
from pathlib import Path

import numpy as np

DIR = Path("results/timed")
ids = [line.strip() for line in open("results/sample500.txt") if line.strip()]


def timing(name: str) -> tuple[dict, dict]:
    rows = {r["id"]: r for r in map(json.loads, open(DIR / f"{name}.jsonl"))}
    assert set(rows) == set(ids), f"{name}: not the 500-clip sample"
    secs = [rows[i]["seconds"] for i in ids]
    audio = sum(rows[i]["duration"] for i in ids)
    return rows, {"transcribe_seconds": round(sum(secs), 1), "audio_seconds": round(audio, 1),
                  "rtf": round(sum(secs) / audio, 3), "seconds_median": round(statistics.median(secs), 2),
                  "seconds_p95": round(float(np.percentile(secs, 95)), 2), "seconds_max": round(max(secs), 1),
                  "hangs": sum(s > 10 for s in secs)}


pt_rows, pt = timing("pytorch-fp32-sample500")
mlx_rows, mlx = timing("fp16-stable-sample500")
pt_meta = json.loads((DIR / "pytorch-fp32-sample500.meta.json").read_text())
mlx_meta = json.loads((DIR / "fp16-stable-sample500.meta.json").read_text())
pt["memory_peak_gb"] = pt_meta["mps_current_allocated_max_gb"]      # tensors in use on the GPU
pt["memory_held_gb"] = pt_meta["mps_driver_allocated_max_gb"]       # incl. PyTorch's allocator cache
mlx["memory_peak_gb"] = mlx_meta["sessions"][-1]["mlx_peak_gb"]
ratio = [pt_rows[i]["seconds"] / mlx_rows[i]["seconds"] for i in ids]
out = {
    "clips": len(ids),
    "pytorch_fp32": pt,
    "mlx_fp16": mlx,
    "speedup": round(pt["transcribe_seconds"] / mlx["transcribe_seconds"], 2),
    "speedup_per_clip_median": round(statistics.median(ratio), 2),
    "identical_text": sum(pt_rows[i]["text"] == mlx_rows[i]["text"] for i in ids),
    "started": {"pytorch_fp32": pt_meta["started"], "mlx_fp16": mlx_meta["sessions"][-1]["started"]},
}
(DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))

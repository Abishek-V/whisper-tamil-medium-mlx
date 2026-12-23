"""Render the model cards from templates, filling every number from the results files.

Templates (cards/*.template.md) use Python format fields over one context dict, e.g.
`{runs[fp16-stable][wer]:.2f}`. Literal braces are written `{{` and `}}`. Nothing is typed by
hand, so a card can't drift from results/summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path


def context(results: Path = Path("results")) -> dict:
    ctx = json.loads((results / "summary.json").read_text())
    numeric = results / "numeric.json"
    ctx["numeric"] = json.loads(numeric.read_text()) if numeric.exists() else {}
    settings = results / "settings" / "summary.json"
    ctx["settings"] = json.loads(settings.read_text()) if settings.exists() else {}
    return ctx


VARIANTS = {"8bit-stable": 8, "4bit-stable": 4}
MODEL_DIRS = {"fp16-stable": "models/whisper-tamil-medium-mlx",
              "8bit-stable": "models/whisper-tamil-medium-mlx-8bit",
              "4bit-stable": "models/whisper-tamil-medium-mlx-4bit"}
NAMES = {"fp16-stable": "whisper-tamil-medium-mlx",
         "8bit-stable": "whisper-tamil-medium-mlx-8bit",
         "4bit-stable": "whisper-tamil-medium-mlx-4bit"}


def quantised_section(ctx: dict) -> tuple[str, str]:
    """The fp16 card's note on the smaller versions, and its extra speed-table rows, both from
    the gate results."""
    lines, rows = [], []
    for run, bits in VARIANTS.items():
        q, g = ctx["runs"].get(run), ctx["gate"].get(run)
        if q is None or g is None:
            continue
        summary = (f"WER {q['wer']:.2f} vs {ctx['runs']['fp16-stable']['wer']:.2f} for float16 "
                   f"({g['diff_points']:+.2f} points, 95% CI {g['ci95'][0]:+.2f} to "
                   f"{g['ci95'][1]:+.2f}), {q['loops']} loops and {q['hangs']} hangs "
                   f"(float16: {g['loops'][0]} and {g['hangs'][0]}), {q['weights_gb']:.2f} GB")
        if g["pass"]:
            lines.append(f"- **{bits}-bit:** [abishek-v/{NAMES[run]}]"
                         f"(https://huggingface.co/abishek-v/{NAMES[run]}). {summary}.")
            rows.append(f"| This model, {bits}-bit | {q['weights_gb']:.2f} GB | "
                        f"{q['mlx_peak_gb']:.2f} GB | {q['rtf']:.3f} | "
                        f"{q['seconds_median']:.2f} | {q['seconds_p95']:.2f} |\n")
        else:
            lines.append(f"- **{bits}-bit: not released.** It failed the bar set before testing "
                         f"(at most +0.5 WER points against float16, and no more loops or "
                         f"hangs): {summary}.")
    if not lines:
        return "", ""
    head = ("Smaller versions, quantised from this one and tested on the same benchmark "
            "(below):\n\n")
    return head + "\n".join(lines) + "\n", "".join(rows)


def release(out: Path = Path("release"), results: Path = Path("results"),
            cards: Path = Path("cards")) -> list[Path]:
    """Render every card and assemble one upload folder per released model."""
    from whisper_tamil_mlx.convert import copy_model

    ctx = context(results)
    note, rows = quantised_section(ctx)
    text = (cards / "fp16.template.md").read_text()
    text = text.replace("<!--QUANTISED-->\n", note).replace("<!--SPEED-ROWS-->", rows)
    if "<!--" in text:
        left = [ln for ln in text.splitlines() if "<!--" in ln]
        raise SystemExit(f"unfilled markers in the fp16 card: {left}")
    folders = []
    targets = [("fp16-stable", text, ctx)]
    for run, bits in VARIANTS.items():
        if ctx["gate"].get(run, {}).get("pass"):
            qctx = {**ctx, "bits": bits, "q": ctx["runs"][run], "g": ctx["gate"][run]}
            targets.append((run, (cards / "quantized.template.md").read_text(), qctx))
    for run, template_text, c in targets:
        folder = out / NAMES[run]
        copy_model(Path(MODEL_DIRS[run]), folder)
        (folder / "README.md").write_text(template_text.format(**c))
        folders.append(folder)
        print(f"wrote {folder}")
    return folders

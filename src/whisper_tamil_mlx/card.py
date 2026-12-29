"""Render the model cards from templates, filling every number from the results files.

Templates (cards/*.template.md) use Python format fields over one context dict, e.g.
`{runs[fp16-stable][wer]:.2f}`. Literal braces are written `{{` and `}}`. Nothing is typed by
hand, so a card can't drift from results/summary.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def context(results: Path = Path("results")) -> dict:
    ctx = json.loads((results / "summary.json").read_text())
    numeric = results / "numeric.json"
    ctx["numeric"] = json.loads(numeric.read_text()) if numeric.exists() else {}
    settings = results / "settings" / "summary.json"
    ctx["settings"] = json.loads(settings.read_text()) if settings.exists() else {}
    timed = results / "timed" / "summary.json"
    ctx["timed"] = json.loads(timed.read_text()) if timed.exists() else {}
    ctx["hf_user"] = HF_USER
    return ctx


HF_USER = "abysss2"  # the Hugging Face account the models are published under

VARIANTS = {"8bit-stable": 8, "4bit-stable": 4}
MODEL_DIRS = {"fp16-stable": "models/whisper-tamil-medium-mlx",
              "8bit-stable": "models/whisper-tamil-medium-mlx-8bit",
              "4bit-stable": "models/whisper-tamil-medium-mlx-4bit"}
NAMES = {"fp16-stable": "whisper-tamil-medium-mlx",
         "8bit-stable": "whisper-tamil-medium-mlx-8bit",
         "4bit-stable": "whisper-tamil-medium-mlx-4bit"}


# What reading a failed variant's loops by hand showed (JOURNAL.md 6.3); format fields: q = the
# variant's summary, b = float16's.
FAIL_NOTES = {
    "4bit-stable": ("Most of its extra loops ran into the token cap ({q[loops_cap]} clips, "
                    "against {b[loops_cap]} for float16): a short word like \"சரி\" repeated "
                    "until the cap, or a news-style sentence on a near-silent clip."),
}


def quantised_section(ctx: dict) -> tuple[str, str]:
    """The fp16 card's note on the smaller versions, and its extra speed-table rows, both from
    the gate results."""
    lines, rows = [], []
    for run, bits in VARIANTS.items():
        q, g = ctx["runs"].get(run), ctx["gate"].get(run)
        if q is None or g is None:
            continue
        base = ctx["runs"]["fp16-stable"]
        ci = f"95% CI {g['ci95'][0]:+.2f} to {g['ci95'][1]:+.2f}"
        hangs = (f", and {q['hangs']} hangs against {g['hangs'][0]}"
                 if q["hangs"] != g["hangs"][0] else "")
        if g["pass"]:
            lines.append(f"- **{bits}-bit:** [{HF_USER}/{NAMES[run]}]"
                         f"(https://huggingface.co/{HF_USER}/{NAMES[run]}), "
                         f"{q['weights_gb']:.2f} GB. WER {q['wer']:.2f} against "
                         f"{base['wer']:.2f} for float16 ({g['diff_points']:+.2f} points, {ci}), "
                         f"and {q['loops']} loops against {g['loops'][0]}{hangs}.")
            rows.append(f"| This model, {bits}-bit | {q['weights_gb']:.2f} GB | "
                        f"{q['mlx_peak_gb']:.2f} GB | {q['rtf']:.3f} | "
                        f"{q['seconds_median']:.2f} | {q['seconds_p95']:.2f} |\n")
        else:
            note = FAIL_NOTES.get(run, "")
            if note:
                note = " " + note.format(q=q, b=base)
            lines.append(f"- **{bits}-bit: not released.** It is {q['weights_gb']:.2f} GB, but its "
                         f"WER was {q['wer']:.2f} ({g['diff_points']:+.2f} points, {ci}), "
                         f"with {q['loops']} loops against {g['loops'][0]}{hangs}. That fails "
                         f"the bar set before testing: at most +0.5 WER points against "
                         f"float16, and no more loops or hangs.{note}")
    if not lines:
        return "", ""
    head = "Both were quantised from this one and run on the same benchmark:\n\n"
    return head + "\n".join(lines) + "\n", "".join(rows)


README_ROWS = [("fp16-stable", "float16, recommended settings"),
               ("fp16-default", "float16, mlx-whisper's default decoding"),
               ("8bit-stable", "8-bit, recommended settings"),
               ("4bit-stable", "4-bit, recommended settings"),
               ("turbo-stable", "whisper-large-v3-turbo, recommended settings")]


def readme_results(ctx: dict, cards: Path = Path("cards")) -> str:
    """The README's results block: one row per finished run, and the gate outcome."""
    rows = []
    for run, label in README_ROWS:
        r = ctx["runs"].get(run)
        if r is None:
            continue
        rows.append(f"| {label} | {r['wer']:.2f} | {r['cer']:.2f} | {r['wer_verbatim']:.2f} | "
                    f"{r['rtf']:.3f} | {r['loops']} | {r['hangs']} | {r['weights_gb']:.2f} GB |")
    gate = []
    for run, bits in VARIANTS.items():
        g = ctx["gate"].get(run)
        if g is None:
            continue
        verdict = ("passed, released" if g["pass"]
                   else "failed, not released")
        gate.append(f"{bits}-bit: {g['diff_points']:+.2f} WER points against float16 (95% CI "
                    f"{g['ci95'][0]:+.2f} to {g['ci95'][1]:+.2f}), loops {g['loops'][0]} → "
                    f"{g['loops'][1]}, hangs {g['hangs'][0]} → {g['hangs'][1]}: {verdict}.")
    gate_text = ""
    if gate:
        gate_text = ("\nThe 8-bit and 4-bit versions had to meet a bar set before testing: at "
                     "most +0.5 WER points against float16, and no more loops or hangs.\n\n"
                     + "\n".join(f"- {x}" for x in gate) + "\n")
    text = (cards / "readme_results.template.md").read_text()
    return text.format(**ctx, result_rows="\n".join(rows), gate_text=gate_text)


def update_readme(ctx: dict, readme: Path = Path("README.md"),
                  cards: Path = Path("cards")) -> None:
    """Replace the block between the README's RESULTS markers with freshly rendered results."""
    start, end = "<!-- RESULTS -->\n", "<!-- /RESULTS -->"
    text = readme.read_text()
    if start not in text or end not in text:
        raise SystemExit(f"{readme} lacks the RESULTS markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    text = head + start + readme_results(ctx, cards) + end + tail
    left = [ln for ln in text.splitlines() if "<!--" in ln and "RESULTS" not in ln]
    if left:
        raise SystemExit(f"unfilled markers in {readme}: {left}")
    readme.write_text(text)
    print(f"updated {readme}")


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
        # Apache-2.0 §4(a): recipients get a copy of the licence.
        shutil.copy2("LICENSE", folder / "LICENSE")
        (folder / "README.md").write_text(template_text.format(**c))
        folders.append(folder)
        print(f"wrote {folder}")
    update_readme(ctx, cards=cards)
    return folders

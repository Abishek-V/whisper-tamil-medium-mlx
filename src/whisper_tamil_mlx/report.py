"""Build results/summary.json and results/report.md from the runs in results/clips/."""

from __future__ import annotations

import json
import math
from pathlib import Path

from whisper_tamil_mlx.cli import GATE_POINTS, PARITY_RUN, RUNS
from whisper_tamil_mlx.data import DURATION_BUCKETS, load_meta
from whisper_tamil_mlx.decoding import MLX_DEFAULT_SAMPLE_LEN
from whisper_tamil_mlx.score import (
    HANG_SECONDS,
    LOOP_REPEATS,
    load_run,
    paired_bootstrap,
    score_clips,
    summarize,
)


def run_meta(path: Path) -> dict:
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text())
    sessions = meta.get("sessions", [])
    out = {"model_path": meta.get("model_path"),
           "weights_sha256": meta.get("settings", {}).get("weights_sha256"),
           "machine": meta.get("machine")}
    if sessions:
        out["mlx_peak_gb"] = max(s["mlx_peak_gb"] for s in sessions)
        out["process_max_rss_gb"] = max(s["process_max_rss_gb"] for s in sessions)
        out["sessions"] = len(sessions)
    if meta.get("model_path"):
        weights = Path(meta["model_path"]).expanduser() / "weights.safetensors"
        if weights.exists():
            out["weights_gb"] = round(weights.stat().st_size / 1e9, 3)
    return out


def build(clips_dir: Path, out_dir: Path, require_full: bool = True) -> dict:
    meta = load_meta()
    all_ids = [m["id"] for m in meta]
    summary: dict = {"clips_in_split": len(meta), "loop_repeats": LOOP_REPEATS,
                     "hang_seconds": HANG_SECONDS, "runs": {}, "skipped": {}}
    rows_by_run: dict[str, list[dict]] = {}
    runs: dict[str, dict] = {}
    for name in RUNS:
        path = clips_dir / f"{name}.jsonl"
        if not path.exists():
            summary["skipped"][name] = "not run"
            continue
        run = load_run(path)
        if require_full and any(i not in run for i in all_ids):
            summary["skipped"][name] = f"incomplete: {len(run)}/{len(all_ids)} clips"
            continue
        runs[name] = run
    # Full mode: every scored run covers the whole split. Partial mode: every run is scored on
    # the clips all of them share, so their numbers stay comparable.
    ids = [i for i in all_ids if all(i in r for r in runs.values())]
    summary["scored_on_clips"] = len(ids)
    for name, run in runs.items():
        desc, _, decode, pad = RUNS[name]
        rows = score_clips(run, meta, ids)
        rows_by_run[name] = rows
        s = summarize(rows)
        s.update(description=desc, decode=decode, pad_to_30s=pad,
                 **run_meta(clips_dir / f"{name}.jsonl"))
        s["raw_without_cleanup"] = {
            k: summarize(score_clips(run, meta, ids, field="text_raw"))[k]
            for k in ("wer", "cer", "wer_verbatim")
        }
        summary["runs"][name] = s

    base = rows_by_run.get("fp16-stable")
    summary["gate"] = {}
    for name in ("8bit-stable", "4bit-stable"):
        if base is None or name not in rows_by_run:
            continue
        b, q = summary["runs"]["fp16-stable"], summary["runs"][name]
        boot = paired_bootstrap(base, rows_by_run[name])
        passed = (boot["diff_points_exact"] <= GATE_POINTS and q["loops"] <= b["loops"]
                  and q["hangs"] <= b["hangs"])
        summary["gate"][name] = {**boot, "loops": [b["loops"], q["loops"]],
                                 "hangs": [b["hangs"], q["hangs"]], "pass": passed}
    for name in ("turbo-stable", "fp16-default"):
        if base is not None and name in rows_by_run:
            summary["runs"][name]["vs_fp16_stable"] = paired_bootstrap(base, rows_by_run[name])
            summary["runs"][name]["rtf_ratio_vs_fp16_stable"] = round(
                summary["runs"][name]["rtf"] / summary["runs"]["fp16-stable"]["rtf"], 1)
    if base is not None and "fp16-default" in rows_by_run:
        # Default decoding's own cap is 224 tokens. A kept capped decode on a clip whose stable
        # output needed more than 224 tokens, with no repeat, is long speech cut off, not a loop.
        d = rows_by_run["fp16-default"]
        summary["runs"]["fp16-default"]["cap_hits_long_speech"] = sum(
            x["hit_cap"] and b["tokens_window_max"] > MLX_DEFAULT_SAMPLE_LEN
            and not b["loop_repeat"] for x, b in zip(d, base, strict=True))
        summary["runs"]["fp16-default"]["loops_other"] = (
            summary["runs"]["fp16-default"]["loops"]
            - summary["runs"]["fp16-default"]["cap_hits_long_speech"])
        summary["runs"]["fp16-default"]["hangs_with_fallback"] = sum(
            x["hang"] and x["fallback"] for x in d)
        # Did the temperature retries help? Per retried clip, the kept output against the one
        # greedy pass of the recommended settings.
        fb = [(x, b) for x, b in zip(d, base, strict=True) if x["fallback"] and not x["ref_empty"]]
        summary["runs"]["fp16-default"]["fallback_vs_stable"] = {
            "clips": len(fb),
            "more_errors": sum(x["word_errors"] > b["word_errors"] for x, b in fb),
            "fewer_errors": sum(x["word_errors"] < b["word_errors"] for x, b in fb)}
    if base is not None and "turbo-stable" in rows_by_run:
        # The references never contain digits, Latin letters or other scripts, so such output
        # always counts as wrong. Scored on the clips where turbo wrote only Tamil script, the
        # gap shows how much of turbo's deficit that rule explains.
        turbo = rows_by_run["turbo-stable"]
        keep = [i for i, r in enumerate(turbo)
                if not (r["has_digit"] or r["has_latin"] or r["other_script"])]
        t_rows, b_rows = [turbo[i] for i in keep], [base[i] for i in keep]
        summary["runs"]["turbo-stable"]["tamil_script_only"] = {
            "clips": len(keep), "scored_clips": sum(not r["ref_empty"] for r in t_rows),
            "turbo_wer": summarize(t_rows)["wer"], "fp16_wer": summarize(b_rows)["wer"],
            "turbo_minus_fp16": paired_bootstrap(b_rows, t_rows),
        }

    parity_path = clips_dir / f"{PARITY_RUN}.jsonl"
    if parity_path.exists() and (clips_dir / "fp16-stable.jsonl").exists():
        pt = load_run(parity_path)
        mx_run = load_run(clips_dir / "fp16-stable.jsonl")
        ids = [i for i in all_ids if i in pt and i in mx_run]
        pt_rows = score_clips(pt, meta, ids)
        mx_rows = score_clips(mx_run, meta, ids)
        pt_raw = score_clips(pt, meta, ids, field="text_raw")
        mx_raw = score_clips(mx_run, meta, ids, field="text_raw")
        summary["parity"] = {
            "clips": len(ids),
            "pytorch_fp32": {k: summarize(pt_rows)[k] for k in ("wer", "cer", "loops")},
            "mlx_fp16": {k: summarize(mx_rows)[k] for k in ("wer", "cer", "loops")},
            "pytorch_fp32_raw_wer": summarize(pt_raw)["wer"],
            "mlx_fp16_raw_wer": summarize(mx_raw)["wer"],
            "identical_outputs": sum(x["hyp"] == y["hyp"] for x, y in zip(pt_rows, mx_rows,
                                                                          strict=True)),
            "mlx_minus_pytorch": paired_bootstrap(pt_rows, mx_rows),
            "meta": json.loads(parity_path.with_suffix(".meta.json").read_text())
            if parity_path.with_suffix(".meta.json").exists() else {},
        }

    settings_dir = out_dir / "settings"
    if (settings_dir / "fp16-stable.jsonl").exists():
        settings_summary(settings_dir, meta, clips_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "report.md").write_text(render(summary))
    print(f"wrote {out_dir / 'summary.json'} and {out_dir / 'report.md'}")
    return summary


def settings_summary(settings_dir: Path, meta: list[dict], clips_dir: Path) -> dict:
    """The padding test (500-clip sample): stock vs padded to 30 s, as JSON for the card."""
    names = {"stock": "fp16-stable", "padded": "fp16-stable-pad"}
    loaded = {k: load_run(settings_dir / f"{v}.jsonl") for k, v in names.items()}
    ids = [m["id"] for m in meta if all(m["id"] in r for r in loaded.values())]
    rows = {k: score_clips(r, meta, ids) for k, r in loaded.items()}
    out = {"clips": len(ids)}
    for k, r in rows.items():
        sm = summarize(r)
        out[k] = {key: sm[key] for key in ("wer", "cer", "wer_verbatim", "loops", "hangs", "rtf",
                                           "seconds_median", "seconds_p95", "by_duration")}
        out[k]["raw_wer"] = summarize(score_clips(loaded[k], meta, ids, field="text_raw"))["wer"]
    out["padded_minus_stock"] = paired_bootstrap(rows["stock"], rows["padded"])
    out.update(turbo_settings(settings_dir, clips_dir, meta))
    (settings_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


TURBO_KEYS = ("wer", "cer", "loops", "loops_repeat", "loops_cap", "cap_hits_retried", "hangs",
              "fallback_clips",
              "empty_outputs", "outputs_with_latin", "outputs_with_other_script", "clips")


def turbo_settings(settings_dir: Path, clips_dir: Path, meta: list[dict]) -> dict:
    """Turbo with mlx-whisper's default decoding (500-clip sample, untimed: it shared the GPU
    with the parity run) against turbo-stable from the full run, on the same clips."""
    default_path = settings_dir / "turbo-default.jsonl"
    stable_path = clips_dir / "turbo-stable.jsonl"
    if not default_path.exists() or not stable_path.exists():
        return {}
    runs = {"default": load_run(default_path), "stable": load_run(stable_path)}
    ids = [m["id"] for m in meta if all(m["id"] in r for r in runs.values())]
    rows = {k: score_clips(r, meta, ids) for k, r in runs.items()}
    out = {k: {key: summarize(r)[key] for key in TURBO_KEYS} for k, r in rows.items()}
    out["default_minus_stable"] = paired_bootstrap(rows["stable"], rows["default"])
    return {"turbo": out}


def _f(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def render(s: dict) -> str:
    runs = s["runs"]
    L = ["# IndicVoices Tamil (validation) results", "",
         f"Clips in split: {s['clips_in_split']}; runs scored on {s['scored_on_clips']} "
         "(WER and CER leave out clips whose reference is empty). "
         "WER/CER in %, against the `normalized` "
         "reference unless marked verbatim. Outputs scored after the loop cleanup unless "
         f"marked raw. Loop: a 1–4 word phrase repeated ≥{s['loop_repeats']} times back to "
         "back (and not in the reference), or a window whose kept decode hit the token cap. "
         f"Hang: one clip >{s['hang_seconds']:.0f} s. Differences are computed before "
         "rounding; 95% intervals come from a paired bootstrap over speakers.",
         "", "| run | WER | CER | WER verbatim | RTF | median s/clip | p95 s | max s | loops "
         "| hangs | MLX peak GB | weights GB |", "|---" * 12 + "|"]
    for name, r in runs.items():
        L.append(f"| {name} | {_f(r['wer'])} | {_f(r['cer'])} | {_f(r['wer_verbatim'])} | "
                 f"{_f(r['rtf'], 3)} | {_f(r['seconds_median'], 2)} | {_f(r['seconds_p95'], 2)} "
                 f"| {_f(r['seconds_max'], 1)} | {r['loops']} | {r['hangs']} | "
                 f"{_f(r.get('mlx_peak_gb'))} | {_f(r.get('weights_gb'))} |")
    if s["skipped"]:
        L += ["", "Not scored: " + ", ".join(f"{k} ({v})" for k, v in s["skipped"].items())]
    raws = {n: r["raw_without_cleanup"] for n, r in runs.items() if "raw_without_cleanup" in r}
    if raws:
        L += ["", "Without the cleanup (raw output): " + "; ".join(
            f"{n} WER {_f(w['wer'])}, CER {_f(w['cer'])}, WER verbatim {_f(w['wer_verbatim'])}"
            for n, w in raws.items()) + "."]

    for title, key, names in (("By scenario (WER / CER)", "by_scenario", None),
                              ("By clip duration (WER / CER)", "by_duration",
                               [n for _, _, n in DURATION_BUCKETS])):
        if not runs:
            break
        first = next(iter(runs.values()))
        cols = names or list(first[key])
        L += ["", f"## {title}", "",
              "| run | " + " | ".join(f"{c} ({first[key][c]['clips']} clips, "
                                      f"{first[key][c]['words']} words)" for c in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for name, r in runs.items():
            L.append(f"| {name} | " + " | ".join(
                f"{_f(r[key][c]['wer'])} / {_f(r[key][c]['cer'])}" for c in cols) + " |")

    L += ["", "## Output checks", "",
          "| run | sub / del / ins | fallback clips | empty outputs | with digits | with Latin "
          "| other script | loops (repeat / cap) | capped decodes later retried |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        L.append(f"| {name} | {' / '.join(map(str, r['sub_del_ins']))} | {r['fallback_clips']} "
                 f"| {r['empty_outputs']} | {r['outputs_with_digits']} | "
                 f"{r['outputs_with_latin']} | {r['outputs_with_other_script']} | "
                 f"{r['loops_repeat']} / {r['loops_cap']} | {r['cap_hits_retried']} |")

    if s["gate"]:
        L += ["", f"## Gate (WER at most +{GATE_POINTS} points vs fp16-stable, no more loops "
              "or hangs)", "", "| variant | WER diff (points) | 95% CI | loops fp16→q | "
              "hangs fp16→q | pass |", "|---|---|---|---|---|---|"]
        for name, g in s["gate"].items():
            L.append(f"| {name} | {g['diff_points']:+.2f} | [{g['ci95'][0]:+.2f}, "
                     f"{g['ci95'][1]:+.2f}] | {g['loops'][0]}→{g['loops'][1]} | "
                     f"{g['hangs'][0]}→{g['hangs'][1]} | {'yes' if g['pass'] else 'no'} |")
    vs = {n: r["vs_fp16_stable"] for n, r in runs.items() if "vs_fp16_stable" in r}
    if vs:
        L += ["", "## Against fp16-stable (paired bootstrap over speakers)", ""]
        L += [f"- {n}: {v['diff_points']:+.2f} WER points, 95% CI [{v['ci95'][0]:+.2f}, "
              f"{v['ci95'][1]:+.2f}]" for n, v in vs.items()]

    tso = runs.get("turbo-stable", {}).get("tamil_script_only")
    if tso:
        L += ["", f"Clips where turbo wrote only Tamil script ({tso['clips']}): turbo WER "
              f"{_f(tso['turbo_wer'])}, fp16-stable {_f(tso['fp16_wer'])} "
              f"({tso['turbo_minus_fp16']['diff_points']:+.2f} points, 95% CI "
              f"[{tso['turbo_minus_fp16']['ci95'][0]:+.2f}, "
              f"{tso['turbo_minus_fp16']['ci95'][1]:+.2f}])."]

    if "parity" in s:
        p = s["parity"]
        L += ["", f"## PyTorch original vs MLX fp16 ({p['clips']} clips, stratified sample)", "",
              "| | WER | CER | loops | raw WER |", "|---|---|---|---|---|",
              f"| PyTorch fp32 (transformers) | {_f(p['pytorch_fp32']['wer'])} | "
              f"{_f(p['pytorch_fp32']['cer'])} | {p['pytorch_fp32']['loops']} | "
              f"{_f(p['pytorch_fp32_raw_wer'])} |",
              f"| MLX fp16 (this conversion) | {_f(p['mlx_fp16']['wer'])} | "
              f"{_f(p['mlx_fp16']['cer'])} | {p['mlx_fp16']['loops']} | "
              f"{_f(p['mlx_fp16_raw_wer'])} |", "",
              f"Identical normalised outputs: {p['identical_outputs']} of {p['clips']}. "
              f"MLX − PyTorch: {p['mlx_minus_pytorch']['diff_points']:+.2f} WER points, 95% CI "
              f"[{p['mlx_minus_pytorch']['ci95'][0]:+.2f}, "
              f"{p['mlx_minus_pytorch']['ci95'][1]:+.2f}]."]

    empty = {n: r["empty_ref_outputs"] for n, r in runs.items() if r["empty_ref_outputs"]}
    if empty:
        L += ["", "## Clips with an empty reference (not scored): what each run wrote", ""]
        for n, outs in empty.items():
            L.append(f"- {n}: " + "; ".join(f"`{k}` → “{v}”" for k, v in outs.items()))
    return "\n".join(L) + "\n"


def table(runs: dict[str, Path], baseline: str | None = None) -> str:
    """A compact markdown comparison of any run files, scored on the clips they all share,
    with a speaker-level paired bootstrap against `baseline` (default: the first run)."""
    meta = load_meta()
    loaded = {name: load_run(path) for name, path in runs.items()}
    ids = [m["id"] for m in meta if all(m["id"] in r for r in loaded.values())]
    rows = {name: score_clips(r, meta, ids) for name, r in loaded.items()}
    base = baseline or next(iter(runs))
    L = [f"Scored on {len(ids)} shared clips; WER/CER in % vs `normalized`, after cleanup.", "",
         "| run | WER | CER | WER verbatim | raw WER | Δ WER vs " + base + " (95% CI, by speaker) "
         "| loops | hangs | RTF | median s | p95 s |", "|---" * 11 + "|"]
    for name, r in rows.items():
        s = summarize(r)
        raw = summarize(score_clips(loaded[name], meta, ids, field="text_raw"))["wer"]
        if name == base:
            delta = "—"
        else:
            b = paired_bootstrap(rows[base], r)
            delta = f"{b['diff_points']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]"
        L.append(f"| {name} | {_f(s['wer'])} | {_f(s['cer'])} | {_f(s['wer_verbatim'])} | "
                 f"{_f(raw)} | {delta} | {s['loops']} | {s['hangs']} | {_f(s['rtf'], 3)} | "
                 f"{_f(s['seconds_median'])} | {_f(s['seconds_p95'])} |")
    by = {name: summarize(r)["by_duration"] for name, r in rows.items()}
    cols = [n for _, _, n in DURATION_BUCKETS]
    L += ["", "| run | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    L += [f"| {name} | " + " | ".join(_f(b[c]["wer"]) for c in cols) + " |"
          for name, b in by.items()]
    return "\n".join(L) + "\n"

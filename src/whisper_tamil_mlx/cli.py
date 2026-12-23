"""Command line: `uv run wtm <command>`. Run `uv run wtm -h` for the list."""

from __future__ import annotations

import argparse
from pathlib import Path

RESULTS = Path("results")
CLIPS = RESULTS / "clips"
MODELS = Path("models")
SAMPLE_FILE = RESULTS / "sample500.txt"

# name -> (description, model folder or repo, decode preset, pad clips to 30 s);
# output in results/clips/<name>.jsonl. (Final list set after the settings test; see journal.)
RUNS: dict[str, tuple[str, str, str, bool]] = {
    "fp16-stable": ("this model, fp16, stable decoding (recommended)",
                    "models/whisper-tamil-medium-mlx", "stable", False),
    "fp16-default": ("this model, fp16, mlx-whisper default decoding",
                     "models/whisper-tamil-medium-mlx", "default", False),
    "8bit-stable": ("this model, 8-bit, stable decoding",
                    "models/whisper-tamil-medium-mlx-8bit", "stable", False),
    "4bit-stable": ("this model, 4-bit, stable decoding",
                    "models/whisper-tamil-medium-mlx-4bit", "stable", False),
    "turbo-stable": ("whisper-large-v3-turbo (mlx-community), stable decoding",
                     "mlx-community/whisper-large-v3-turbo", "stable", False),
}
PARITY_RUN = "pytorch-fp32-sample500"
GATE_POINTS = 0.5


def cmd_convert(a) -> None:
    from whisper_tamil_mlx.convert import convert
    from whisper_tamil_mlx.parity import SOURCE_REVISION

    print(convert(Path(a.out), revision=a.revision or SOURCE_REVISION,
                  keep_positions=not a.sinusoid_positions))


def cmd_quantize(a) -> None:
    from whisper_tamil_mlx.convert import quantize

    print(quantize(Path(a.src), Path(a.out), a.bits, a.group_size))


def cmd_compare(a) -> None:
    from whisper_tamil_mlx.convert import compare

    print(compare(Path(a.a), Path(a.b)))


def cmd_sample(a) -> None:
    from whisper_tamil_mlx.data import load_meta, stratified_sample

    ids = stratified_sample(load_meta(), a.n, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} ids -> {a.out}")


def read_ids(path: str | None) -> list[str] | None:
    return [x for x in Path(path).read_text().split() if x] if path else None


def cmd_bench(a) -> None:
    from whisper_tamil_mlx.bench import run

    if a.run:
        _, model, decode, pad = RUNS[a.run]
        out = Path(a.out) if a.out else CLIPS / f"{a.run}.jsonl"
    else:
        model, decode, pad, out = a.model, a.decode, a.pad, Path(a.out)
    run(model, decode, out, read_ids(a.ids), a.limit, pad)


def cmd_parity(a) -> None:
    from whisper_tamil_mlx.parity import run

    run(read_ids(a.ids), Path(a.out), a.device)


def cmd_numeric(a) -> None:
    from whisper_tamil_mlx.numeric import run

    run(read_ids(a.ids), Path(a.out), a.device)


def cmd_table(a) -> None:
    from whisper_tamil_mlx.report import table

    runs = dict(x.split("=", 1) for x in a.runs)
    text = table({k: Path(v) for k, v in runs.items()}, a.baseline)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


def cmd_release(a) -> None:
    from whisper_tamil_mlx.card import release

    release(Path(a.out))


def cmd_score(a) -> None:
    from whisper_tamil_mlx.report import build

    build(Path(a.clips), Path(a.out_dir), require_full=not a.partial)


def main() -> None:
    p = argparse.ArgumentParser(prog="wtm", description=__doc__)
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("convert", help="convert the PyTorch original to MLX fp16")
    s.add_argument("--out", default=str(MODELS / "whisper-tamil-medium-mlx"))
    s.add_argument("--revision", help="source commit (default: the pinned one)")
    s.add_argument("--sinusoid-positions", action="store_true",
                   help="drop the trained encoder position table (as Pesu did)")
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("quantize", help="quantise an fp16 MLX folder")
    s.add_argument("--src", default=str(MODELS / "whisper-tamil-medium-mlx"))
    s.add_argument("--bits", type=int, required=True, choices=[4, 8])
    s.add_argument("--group-size", type=int, default=64)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_quantize)

    s = sub.add_parser("compare", help="max abs difference between two fp16 MLX folders")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("sample", help="write a fixed stratified sample of clip ids")
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(SAMPLE_FILE))
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("bench", help="transcribe IndicVoices Tamil clips")
    s.add_argument("--run", choices=sorted(RUNS), help="a named run (sets model and decode)")
    s.add_argument("--model")
    s.add_argument("--decode", choices=["stable", "default"], default="stable")
    s.add_argument("--pad", action="store_true", help="pad clips to 30 s with silence first")
    s.add_argument("--out")
    s.add_argument("--ids", help="file of clip ids to transcribe (default: all)")
    s.add_argument("--limit", type=int, help="stop after this many new clips")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("parity", help="run the PyTorch original on a set of clips")
    s.add_argument("--ids", default=str(SAMPLE_FILE))
    s.add_argument("--out", default=str(CLIPS / f"{PARITY_RUN}.jsonl"))
    s.add_argument("--device")
    s.set_defaults(func=cmd_parity)

    s = sub.add_parser("numeric", help="teacher-forced logits: PyTorch vs MLX variants")
    s.add_argument("--ids", default=str(SAMPLE_FILE))
    s.add_argument("--out", default=str(RESULTS / "numeric.json"))
    s.add_argument("--device")
    s.set_defaults(func=cmd_numeric)

    s = sub.add_parser("table", help="compare run files on their shared clips")
    s.add_argument("runs", nargs="+", help="name=path/to/run.jsonl")
    s.add_argument("--baseline")
    s.add_argument("--out")
    s.set_defaults(func=cmd_table)

    s = sub.add_parser("release", help="render the cards and assemble the upload folders")
    s.add_argument("--out", default="release")
    s.set_defaults(func=cmd_release)

    s = sub.add_parser("score", help="score the runs and write results/summary.json + report.md")
    s.add_argument("--clips", default=str(CLIPS))
    s.add_argument("--out-dir", default=str(RESULTS))
    s.add_argument("--partial", action="store_true", help="also score incomplete runs")
    s.set_defaults(func=cmd_score)

    a = p.parse_args()
    if getattr(a, "func", None) is cmd_bench and not a.run and not (a.model and a.out):
        p.error("bench needs --run, or --model and --out")
    a.func(a)


if __name__ == "__main__":
    main()

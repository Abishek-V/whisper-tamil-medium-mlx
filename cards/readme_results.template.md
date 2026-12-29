## Results

AI4Bharat [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), Tamil validation
split: {runs[fp16-stable][clips]:,} clips, {runs[fp16-stable][audio_hours]:.2f} hours,
{runs[fp16-stable][speakers]} speakers, released after the model, so it can't have been trained
on it. WER and CER in %, against the `normalized` reference. Real-time factor (processing time ÷
audio length) measured on an Apple M5 (24 GB).

| | WER | CER | WER (verbatim) | Real-time factor | Loops | Hangs | Weights |
|---|---|---|---|---|---|---|---|
{result_rows}
{gate_text}

The [model card](https://huggingface.co/{hf_user}/whisper-tamil-medium-mlx) explains the
settings, the scoring and the weak spots. [`results/report.md`](results/report.md) has the
detailed tables (by scenario, by duration, output checks, the PyTorch parity check),
`results/summary.json` the same numbers as JSON, `results/numeric.json` the teacher-forced
check, and `results/settings/` the extra runs on the 500-clip sample.

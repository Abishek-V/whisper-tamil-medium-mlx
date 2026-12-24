## Results

AI4Bharat [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), Tamil validation
split: {runs[fp16-stable][clips]:,} clips, {runs[fp16-stable][audio_hours]:.2f} hours,
{runs[fp16-stable][speakers]} speakers, released after the model, so it has never seen them.
WER and CER in %, against the `normalized` reference, on an Apple M5 (24 GB).

| | WER | CER | WER (verbatim) | Real-time factor | Loops | Hangs | Weights |
|---|---|---|---|---|---|---|---|
{result_rows}
{gate_text}

The model card on Hugging Face explains the settings, the scoring and the weak spots.
[`results/report.md`](results/report.md) has every table (by scenario, by duration, output
checks, the PyTorch parity check), and `results/summary.json` the same numbers as JSON.

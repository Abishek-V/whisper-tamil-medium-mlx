"""Numerical check of the conversion: identical inputs through the PyTorch original and the MLX
copies, compared position by position.

Every model sees the same log-mel (mlx-whisper's own, as transcribe() computes it) and the same
token prefix: <|startoftranscript|><|ta|><|transcribe|><|notimestamps|> followed by the
clip's reference transcript (`normalized`), i.e. teacher forcing. So decoding-loop differences
play no part: this measures only what the weights (and the frameworks' arithmetic) do.

Variants compared with PyTorch fp32 (transformers):
- mlx-fp32: the PyTorch weights mapped to MLX in memory, kept in float32. Differences here come
  from the framework and the dropped encoder position table (sinusoids instead).
- mlx-fp16, mlx-8bit, mlx-4bit: the release folders. These add precision loss on top.
- mlx-fp16-sinusoid: the fp16 release with mlx-whisper's computed sinusoidal positions in place
  of the trained table, i.e. what the conversion would be if the table were dropped (as Pesu's
  first conversion did). Shows what keeping the table is worth.

Per variant, over all predicted positions: next-token (top-1) agreement with PyTorch, mean
KL(PyTorch || variant) in nats, max |logit difference|, and the mean negative log-likelihood of
the reference tokens. Per clip: the encoder output's max |difference| and cosine similarity.
Needs the `convert` extra.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from whisper_tamil_mlx.convert import SOURCE, dimensions, mlx_weights
from whisper_tamil_mlx.data import iter_clips, load_meta
from whisper_tamil_mlx.parity import SOURCE_REVISION
from whisper_tamil_mlx.score import normalize

FOLDERS = {
    "mlx-fp16": "models/whisper-tamil-medium-mlx",
    "mlx-8bit": "models/whisper-tamil-medium-mlx-8bit",
    "mlx-4bit": "models/whisper-tamil-medium-mlx-4bit",
}


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def run(ids: list[str], out: Path, device: str | None = None) -> dict:
    import mlx.core as mx
    import torch
    from huggingface_hub import snapshot_download
    from mlx.utils import tree_unflatten
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.load_models import load_model
    from mlx_whisper.tokenizer import get_tokenizer
    from mlx_whisper.whisper import ModelDimensions, Whisper, sinusoids
    from transformers import WhisperForConditionalGeneration

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    source = snapshot_download(SOURCE, revision=SOURCE_REVISION,
                               allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
    pt = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    dims = dimensions(pt.config)
    fp32 = Whisper(ModelDimensions(**dims), mx.float32)
    fp32.update(tree_unflatten(list(mlx_weights(pt.state_dict(), dims, mx.float32).items())))
    mx.eval(fp32.parameters())
    pt = pt.to(device).eval()
    variants = {"mlx-fp32": fp32}
    variants |= {name: load_model(folder, mx.float16) for name, folder in FOLDERS.items()}
    sinusoid = load_model(FOLDERS["mlx-fp16"], mx.float16)
    sinusoid.encoder._positional_embedding = sinusoids(
        dims["n_audio_ctx"], dims["n_audio_state"]).astype(mx.float16)
    variants["mlx-fp16-sinusoid"] = sinusoid

    tokenizer = get_tokenizer(True, num_languages=99, language="ta", task="transcribe")
    prompt = list(tokenizer.sot_sequence_including_notimestamps)
    refs = {m["id"]: normalize(m["normalized"], strip_tags=True) for m in load_meta()}
    n_ctx = dims["n_text_ctx"]

    stats = {name: {"positions": 0, "agree": 0, "kl_sum": 0.0, "max_logit_diff": 0.0,
                    "nll_sum": 0.0, "enc_max_diff": 0.0, "enc_cos_min": 1.0}
             for name in variants}
    stats["pytorch-fp32"] = {"positions": 0, "nll_sum": 0.0}
    t0 = time.perf_counter()
    n = 0
    for clip in iter_clips(ids):
        ref = refs[clip["id"]]
        if not ref:
            continue
        text_tokens = tokenizer.encode(" " + ref)
        tokens = (prompt + text_tokens + [tokenizer.eot])[:n_ctx]
        targets = np.array(tokens[len(prompt):])  # what each position from the last prompt
        inputs = tokens[:-1]                      # token onward should predict
        first = len(prompt) - 1

        mel = log_mel_spectrogram(clip["audio"], n_mels=dims["n_mels"], padding=N_SAMPLES)
        mel = pad_or_trim(mel[:N_FRAMES], N_FRAMES, axis=-2)  # (3000, 80), as transcribe()
        mel_np = np.array(mel.astype(mx.float32))

        with torch.no_grad():
            feats = torch.from_numpy(mel_np.T[None].copy()).to(device)
            enc_pt = pt.model.encoder(feats).last_hidden_state
            logits_pt = pt(encoder_outputs=(enc_pt,),
                           decoder_input_ids=torch.tensor([inputs], device=device)).logits
        enc_pt = enc_pt[0].float().cpu().numpy()
        lp_pt = _log_softmax(logits_pt[0, first:].float().cpu().numpy())
        idx = np.arange(len(targets))
        stats["pytorch-fp32"]["positions"] += len(targets)
        stats["pytorch-fp32"]["nll_sum"] += float(-lp_pt[idx, targets].sum())
        top_pt = lp_pt.argmax(axis=-1)
        p_pt = np.exp(lp_pt)

        for name, model in variants.items():
            dtype = mx.float32 if name == "mlx-fp32" else mx.float16
            enc = model.encoder(mel[None].astype(dtype))
            logits = model.decoder(mx.array([inputs]), enc)[0]
            enc_np = np.array(enc[0].astype(mx.float32))
            lg = np.array(logits[0, first:].astype(mx.float32))
            lp = _log_softmax(lg)
            s = stats[name]
            s["positions"] += len(targets)
            s["agree"] += int((lp.argmax(axis=-1) == top_pt).sum())
            s["kl_sum"] += float((p_pt * (lp_pt - lp)).sum())
            s["max_logit_diff"] = max(s["max_logit_diff"], float(np.abs(
                lg - logits_pt[0, first:].float().cpu().numpy()).max()))
            s["nll_sum"] += float(-lp[idx, targets].sum())
            s["enc_max_diff"] = max(s["enc_max_diff"], float(np.abs(enc_np - enc_pt).max()))
            cos = (enc_np * enc_pt).sum(-1) / (np.linalg.norm(enc_np, axis=-1)
                                                * np.linalg.norm(enc_pt, axis=-1))
            s["enc_cos_min"] = min(s["enc_cos_min"], float(cos.min()))
        n += 1
        if n % 50 == 0:
            print(f"{n} clips ({time.perf_counter() - t0:.0f} s)", flush=True)

    summary = {"clips": n, "device": device, "reference": "normalized (teacher-forced)",
               "variants": {}}
    for name, s in stats.items():
        row = {"positions": s["positions"],
               "ref_nll_per_token": round(s["nll_sum"] / s["positions"], 5)}
        if name != "pytorch-fp32":
            row.update({
                "top1_agreement_pct": round(100 * s["agree"] / s["positions"], 3),
                "mean_kl_nats": round(s["kl_sum"] / s["positions"], 6),
                "max_abs_logit_diff": round(s["max_logit_diff"], 4),
                "encoder_max_abs_diff": round(s["enc_max_diff"], 4),
                "encoder_min_cosine": round(s["enc_cos_min"], 6),
            })
        summary["variants"][name] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary

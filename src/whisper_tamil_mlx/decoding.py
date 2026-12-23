"""Decoding settings and transcript cleanup, both from Pesu (Tamil dictation on macOS).

"stable" is the recommended setting: one greedy decode, without the previous window's text
as a prompt, and a cap on tokens per window. "default" is mlx-whisper's own behaviour: a
decode that looks bad (repetitive or improbable) is redone at temperatures 0.2 ... 1.0, which
on Tamil took up to 47 s a clip in Pesu, and the sampled retries were often garbage.
"""

from __future__ import annotations

import re
import unicodedata

PRESETS: dict[str, dict] = {
    "default": {},
    "stable": {"temperature": 0.0, "condition_on_previous_text": False},
}

# A decode much longer than the speech warrants is a repetition loop, so the stable preset caps
# the tokens per 30 s window at 24 + 25 per second of audio. IndicVoices Tamil references run
# at a median 15.6 Whisper tokens per second (95th percentile 21.4), and this model writes
# about 0.8 times the reference's token count, so the cap leaves about 2x headroom.
TOKENS_BASE = 24
TOKENS_PER_SECOND = 25
# The cap may not exceed what fits in the decoder's 448-token context after the 3-token
# prompt (<|startoftranscript|><|ta|><|transcribe|>). Pesu used mlx-whisper's default, 224
# (half the context), which cut off clips longer than about 16 s mid-sentence: this model
# never emits a timestamp mid-clip, so mlx-whisper skips the rest of a full window.
MAX_SAMPLE_LEN = 448 - 3
MLX_DEFAULT_SAMPLE_LEN = 448 // 2  # what mlx-whisper uses when sample_len is not given


def sample_len(seconds: float) -> int:
    """Most tokens a decode of `seconds` of audio may produce."""
    return min(MAX_SAMPLE_LEN, int(TOKENS_BASE + TOKENS_PER_SECOND * min(seconds, 30.0)))


def decode_options(preset: str, seconds: float) -> dict:
    """Keyword arguments for mlx_whisper.transcribe() for `preset` and a clip of `seconds`."""
    options = dict(PRESETS[preset])
    if options.get("temperature") == 0.0:
        options["sample_len"] = sample_len(seconds)
    return options


WINDOW_SAMPLES = 30 * 16_000


def pad_audio(audio):
    """Pad a clip shorter than 30 s with silence (zero samples) to 30 s.

    transformers' feature extractor, which vasista22 trained with, pads the waveform before the
    log-mel, so the padding the model saw is the log-mel of silence. mlx_whisper.transcribe()
    instead takes the log-mel of the speech only and pads it with 0.0, a much louder value the
    model never saw in training. Padding the audio first makes mlx-whisper's input match."""
    import numpy as np

    if len(audio) >= WINDOW_SAMPLES:
        return audio
    return np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))


# --- cleanup -------------------------------------------------------------------------------

MAX_REPEATS = 2  # a word or phrase may appear this many times in a row ("சரி சரி")
MAX_PHRASE = 4  # longest repeated phrase (in words) that is collapsed
_ALLOWED_SCRIPTS = ("TAMIL", "LATIN")


def _foreign(word: str) -> bool:
    """True if the word has a letter from a script other than Tamil or Latin."""
    for ch in word:
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            if not unicodedata.name(ch, "").startswith(_ALLOWED_SCRIPTS):
                return True
    return False


def drop_foreign_words(text: str) -> str:
    return " ".join(w for w in text.split() if not _foreign(w))


def collapse_repeats(text: str) -> str:
    """Cut runs where the same 1..MAX_PHRASE-word phrase repeats more than MAX_REPEATS times
    back to back down to MAX_REPEATS. A loop that trails off mid-word loses its last piece."""
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        collapsed = False
        for size in range(1, MAX_PHRASE + 1):
            phrase = words[i : i + size]
            if len(phrase) < size:
                break
            n = 1
            while words[i + n * size : i + (n + 1) * size] == phrase:
                n += 1
            if n > MAX_REPEATS:
                out.extend(phrase * MAX_REPEATS)
                i += n * size
                # A loop usually trails off in a partial copy ("கிறான் க"): drop it.
                while i < len(words) and words[i] != phrase[0] and phrase[0].startswith(words[i]):
                    i += 1
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            i += 1
    return " ".join(out)


def longest_repeat(text: str) -> int:
    """How many times the most-repeated 1..MAX_PHRASE-word phrase occurs back to back."""
    words = text.split()
    best = 1 if words else 0
    for size in range(1, MAX_PHRASE + 1):
        for i in range(len(words) - size + 1):
            phrase = words[i : i + size]
            n = 1
            while words[i + n * size : i + (n + 1) * size] == phrase:
                n += 1
            best = max(best, n)
    return best


def clean_transcript(text: str) -> str:
    return re.sub(r"\s+", " ", collapse_repeats(drop_foreign_words(text))).strip()

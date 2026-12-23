"""LFM3 read-aloud on Studio's MLX backend, real 4-bit weights: whole text in one go (as before
unsloth#25155) against short parts, the seed, and the token budget. Speech is checked with Whisper.

    python jobs/mlx_lfm3_speech.py [--model LiquidAI/LFM3-Audio-2B-MLX-4bit] [--sentences 16]
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

import re

ROWS = """elephant|The first story is about an elephant who walked slowly down to the river.
piano|My neighbour plays the piano every evening after dinner.
volcano|Scientists climbed the volcano to measure the heat of the ground.
umbrella|She forgot her umbrella on the train and got wet on the way home.
library|The library opens at nine and closes late on Thursdays.
bicycle|He repaired his bicycle with a borrowed wrench.
chocolate|They shared a bar of chocolate while waiting for the bus.
hospital|The new hospital has a garden on the roof.
butterfly|A yellow butterfly landed on the kitchen window.
mountain|We could see the mountain clearly after the storm.
guitar|Her brother bought an old guitar at the market.
penguin|The penguin slid across the ice and into the water.
newspaper|Grandfather reads the newspaper with a cup of tea.
tomato|Every tomato in the garden turned red in the same week.
astronaut|The astronaut waved to the crowd before the launch.
blanket|The child was asleep under a warm blanket.
dentist|I have to visit the dentist on Tuesday morning.
lighthouse|The lighthouse guided the small boats back to shore.
potato|He peeled one potato after another for the soup.
diamond|The museum keeps the diamond behind thick glass.
violin|A young girl practised the violin in the hall.
calendar|Please mark the date on your calendar.
kangaroo|The kangaroo jumped over the low fence.
sandwich|I made a sandwich with cheese and pickles.
telescope|Through the telescope we saw the rings of Saturn.
pharmacy|The pharmacy on the corner sells good soap.
dolphin|A dolphin swam beside the ferry for an hour.
candle|She lit a candle when the power went out.
engineer|The engineer checked every bolt on the bridge.
pumpkin|They carved a pumpkin and put it by the door.
wallet|He found his wallet under the front seat.
rainbow|After the rain a rainbow stretched over the valley.
""".strip().splitlines()
PAIRS = [row.split("|") for row in ROWS]


def text(n):
    return " ".join(s for _, s in PAIRS[:n])


def score(transcript, n):
    words = re.findall(r"[a-z]+", transcript.lower())
    hits = {k: sum(w.startswith(k[:-1]) for w in words) for k, _ in PAIRS[:n]}
    return {
        "heard": sum(c > 0 for c in hits.values()),
        "of": n,
        "repeated": [k for k, c in hits.items() if c > 1],
        "missing": [k for k, c in hits.items() if not c],
        "spoken_words": len(words),
    }


def _need(mod, pip):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip])


def main():
    p = C.base_parser(
        "mlx_lfm3_speech", "LiquidAI/LFM3-Audio-2B-MLX-4bit", "LiquidAI/LFM3-Audio-2B-MLX-4bit", 0
    )
    p.add_argument("--sentences", type = int, default = 16)
    a = C.resolve_args(p)
    a.backend = "auto"
    with C.JobRecorder(a, backend_hint = "mlx") as rec:
        try:
            import mlx.core as mx
        except ImportError:
            rec.skip("needs Apple Silicon")
        for mod, pip in (
            ("structlog", "structlog"),
            ("fastapi", "fastapi"),
            ("mlx_audio", "mlx-audio"),
            ("soundfile", "soundfile"),
            ("mlx_whisper", "mlx-whisper"),
        ):
            _need(mod, pip)
        import mlx_whisper
        import numpy as np
        import soundfile as sf

        root = Path(os.environ.get("GITHUB_WORKSPACE") or Path.cwd())
        sys.path.insert(0, str(root / "studio" / "backend"))
        from core.inference import mlx_inference
        from utils.models.model_config import ModelConfig

        split = mlx_inference.split_for_speech
        backend = mlx_inference.MLXInferenceBackend()
        # As Studio's downloader does: mlx-lm's own patterns skip audio_tokenizer/model.safetensors.
        from huggingface_hub import snapshot_download

        print("snapshot", snapshot_download(a.model), flush = True)
        config = ModelConfig.from_identifier(a.model)
        rec.check("loaded", backend.load_model(config), mx.default_device())

        entry = backend.models[backend.active_model_name]
        path = Path(str(getattr(backend._model, "model_path", "")))
        print(
            "model_path",
            path,
            sorted(str(f.relative_to(path)) for f in path.glob("*/*")) if path.is_dir() else "gone",
            flush = True,
        )
        rec.check(
            "reads_aloud",
            entry.get("audio_workflows") == ["speak"],
            {k: entry.get(k) for k in ("audio_type", "speaks", "audio_workflows")},
        )

        def speak(
            t,
            parts = True,
            **kw,
        ):
            mlx_inference.split_for_speech = split if parts else (lambda whole: [whole])
            start = time.time()
            wav, rate = backend.generate_audio_response(t, **kw)
            data, got = sf.read(io.BytesIO(wav), dtype = "float32")
            assert got == rate
            return wav, data, rate, backend.last_generation_stats, round(time.time() - start, 1)

        def hear(data, rate):
            at = np.arange(0, len(data) / rate, 1 / 16000)
            clip = np.interp(at, np.arange(len(data)) / rate, data).astype(np.float32)
            return mlx_whisper.transcribe(
                clip, path_or_hf_repo = "mlx-community/whisper-small.en-mlx"
            )["text"]

        t = text(a.sentences)
        got = {}
        for arm in ("whole", "parts"):
            _, data, rate, stats, took = speak(t, arm == "parts", max_new_tokens = 4096, seed = 3407)
            said = hear(data, rate)
            got[arm] = row = dict(
                arm = arm,
                words = len(t.split()),
                parts = len(split(t)) if arm == "parts" else 1,
                audio_s = round(len(data) / rate, 1),
                took_s = took,
                truncated = stats["truncated"],
                usage = stats["usage"],
                ndim = data.ndim,
                **score(said, a.sentences),
            )
            rec.summary(**{arm: row})
            print("ROW", json.dumps(row, default = str), flush = True)
            print("SAID", said[:900], flush = True)
        rec.check(
            "parts_heard",
            got["parts"]["heard"] >= a.sentences - 1 and not got["parts"]["truncated"],
            got["parts"],
        )
        rec.check("whole_loses_text", got["whole"]["heard"] < got["parts"]["heard"], got["whole"])

        short = text(5)
        one, two, other = (speak(short, seed = s)[0] for s in (11, 11, 12))
        rec.check(
            "seed_repeats", one == two and one != other, f"{len(one)} {len(two)} {len(other)} bytes"
        )
        rec.check("seed_reported", backend.last_generation_stats.get("seed") == 12)
        _, data, rate, stats, _ = speak(short, max_new_tokens = 120, seed = 11)
        rec.check(
            "budget_shared",
            stats["truncated"] and stats["usage"]["completion_tokens"] <= 120,
            stats["usage"],
        )


if __name__ == "__main__":
    main()

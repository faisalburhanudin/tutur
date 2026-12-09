"""Fine-tune Piper medium (LibriTTS-R, CC BY 4.0) on the filtered VoxCPM2 clips of a few voices, at the same loudness."""

import importlib.util
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

VOICES = ["1271_1831", "1467_2394", "lv_2814", "lv_3205"]
EPOCHS = int(os.environ.get("EPOCHS", 600))
# 32 runs out of memory when another process shares the 24 GB GPU.
BATCH_SIZE = os.environ.get("BATCH_SIZE", "16")
SPEECH = Path("../speech/out/train")
WAVS = Path("out/wavs")
RUN_DIR = os.environ.get("RUN_DIR", "out/run")


CORE_PYX = "https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/v1.8.0/src/piper/train/vits/monotonic_align/core.pyx"


def build_monotonic_align():
    """The piper-tts wheel lacks this Cython extension, and its source too."""
    pkg = Path(importlib.util.find_spec("piper").submodule_search_locations[0]) / "train/vits/monotonic_align"
    if list((pkg / "monotonic_align").glob("core*.so")):
        return
    urllib.request.urlretrieve(CORE_PYX, pkg / "core.pyx")
    subprocess.run([Path(sys.executable).parent / "cythonize", "-i", "core.pyx"], cwd=pkg, check=True)
    (pkg / "monotonic_align").mkdir(exist_ok=True)
    for so in pkg.glob("core*.so"):
        so.rename(pkg / "monotonic_align" / so.name)


def write_clips():
    WAVS.mkdir(parents=True, exist_ok=True)
    lines = []
    for line in (SPEECH / "filtered.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["voice"] not in VOICES or "|" in r["text"]:
            continue
        # VoxCPM2 keeps the loudness of its reference recording; these differ by up to 25 dB, and Piper learns it.
        audio, sr = sf.read(SPEECH.parent.parent / r["audio"], dtype="float32")
        gain = min(0.1 / (np.sqrt(np.mean(audio**2)) + 1e-9), 0.99 / (np.abs(audio).max() + 1e-9))
        name = Path(r["audio"]).name
        sf.write(WAVS / name, audio * gain, sr)
        lines.append(f"{name}|{r['voice']}|{r['text']}\n")
    Path("out/train.csv").write_text("".join(lines))


def main():
    build_monotonic_align()
    base = hf_hub_download(
        "rhasspy/piper-checkpoints", "en/en_US/libritts_r/medium/best.ckpt", repo_type="dataset", local_dir="out/base"
    )
    write_clips()

    import piper.train.__main__ as cli

    # piper-tts 1.8.0 fails at the end of epoch 0 when the val_mos metric is off and its checkpoint callback stays.
    cli._DEFAULT_CALLBACKS[:] = [c for c in cli._DEFAULT_CALLBACKS if c.monitor != "val_mos"]
    sys.argv = [
        "piper.train",
        "fit",
        "--data.voice_name",
        "tutur",
        "--data.csv_path",
        "out/train.csv",
        "--data.audio_dir",
        str(WAVS),
        "--data.espeak_voice",
        "id",
        "--data.cache_dir",
        "out/cache",
        "--data.config_path",
        "out/config.json",
        "--data.batch_size",
        BATCH_SIZE,
        "--data.num_workers",
        "8",
        "--model.sample_rate",
        "22050",
        "--model.num_speakers",
        str(len(VOICES)),
        "--model.mos_metric",
        "none",
        "--trainer.max_epochs",
        str(EPOCHS),
        "--trainer.default_root_dir",
        RUN_DIR,
    ]
    ckpts = sorted(Path(RUN_DIR).glob("lightning_logs/*/checkpoints/last.ckpt"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        sys.argv += ["--ckpt_path", str(ckpts[-1])]
    else:
        sys.argv += ["--model.warmstart_ckpt", base]
    cli.main()
    Path(RUN_DIR, "done").touch()


if __name__ == "__main__":
    main()

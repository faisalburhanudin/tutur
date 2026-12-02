"""Speak each line of a text file with VoxCPM2, cloning one of 42 reference voices."""

import hashlib
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from voxcpm import VoxCPM

SR = 24000


def write_voices(out):
    """20 male voices from FLEURS (it has almost no female ones), then the female voices in voices.json."""
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet("data/fleurs_train.parquet")
    df = df[(df["num_samples"] / 16000).between(6, 12)].sample(20, random_state=0)
    paths = []
    for _, row in df.iterrows():
        paths.append(out / f"{row['id']}_{row.name}.wav")
        paths[-1].write_bytes(row["audio"]["bytes"])
    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    for name, clips in json.loads(Path("voices.json").read_text()).items():
        parts = [
            x
            for c in clips
            for x in (librosa.effects.trim(librosa.load(Path("data") / c, sr=SR)[0], top_db=35)[0], gap)
        ]
        paths.append(out / f"{name}.wav")
        sf.write(paths[-1], np.concatenate(parts), SR)
    return paths


def main():
    texts, out = sys.argv[1], Path(sys.argv[2])
    voices = write_voices(out / "voices")
    (out / "wavs").mkdir(exist_ok=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    rows = []
    lines = [
        json.loads(line)["text"] if texts.endswith(".jsonl") else line for line in Path(texts).read_text().splitlines()
    ]
    for text in dict.fromkeys(line.strip() for line in lines if line.strip()):
        digest = hashlib.sha1(text.encode()).hexdigest()
        h = int(digest[:8], 16)
        voice = voices[h % len(voices)]
        path = out / "wavs" / f"{digest[:16]}_{voice.stem}.wav"
        if not path.exists():
            torch.manual_seed(h)
            wav = model.generate(text=text, reference_wav_path=str(voice), cfg_value=2.0, inference_timesteps=10)
            sf.write(path, wav, model.tts_model.sample_rate)
            print(path, text, flush=True)
        rows.append({"audio": str(path), "text": text, "voice": voice.stem})
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()

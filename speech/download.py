"""FLEURS Indonesian (male voices) and the clips in voices.json (female voices, Common Voice 19 and LibriVox, CC0)."""

import json
import tarfile
import urllib.request
from pathlib import Path

FLEURS = "https://huggingface.co/api/datasets/google/fleurs/parquet/id_id/train/0.parquet"
CV = "https://huggingface.co/datasets/fsicoli/common_voice_19_0/resolve/main/audio/id/{s}/id_{s}_0.tar"
LV = "https://huggingface.co/datasets/indonesian-nlp/librivox-indonesia/resolve/main/data/audio_{s}.tgz"

data = Path("data")
clips = {c for cs in json.loads(Path("voices.json").read_text()).values() for c in cs}
archives = [(CV.format(s=s), f"cv/id_{s}_0/") for s in ["train", "dev", "test", "other"]]
archives += [(LV.format(s=s), f"librivox/librivox-indonesia/{s}/") for s in ["train", "test"]]

for url, prefix in archives:
    wanted = {c for c in clips if c.startswith(prefix)}
    if not wanted:
        continue
    source = prefix.split("/")[0]
    # Archives are streamed, not saved: only the listed clips are kept (~1 GB read in total).
    with urllib.request.urlopen(url) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
        for member in tar:
            if f"{source}/{member.name}" in wanted:
                tar.extract(member, data / source, filter="data")

urllib.request.urlretrieve(FLEURS, data / "fleurs_train.parquet")

"""Text → synthetic speech → Piper voice → evaluation. Rerun to resume: a step is skipped when its output exists.

Usage: nix develop -c uv run pipeline.py [--smoke]

--smoke runs every step on a copy in smoke/ with a few sentences and 1 epoch.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PY = sys.executable
SMOKE = "--smoke" in sys.argv
N = "40" if SMOKE else "25000"

STEPS = [
    (
        "text",
        "sentences.jsonl",
        [
            [PY, "generate.py", N, "0", "raw0.jsonl"],
            [PY, "filter.py", "raw0.jsonl"],
            [PY, "generate.py", N, "1", "raw1.jsonl"],
            [PY, "filter.py", "raw1.jsonl"],
        ],
    ),
    ("speech", "data/fleurs_train.parquet", [[PY, "download.py"]]),
    ("speech", "out/train/manifest.jsonl", [[PY, "generate.py", "../text/sentences.jsonl", "out/train"]]),
    ("speech", "out/train/filtered.jsonl", [[PY, "filter.py", "out/train"]]),
    ("speech", "out/synth/manifest.jsonl", [[PY, "generate.py", "../text/test.txt", "out/synth"]]),
    ("speech", "out/synth/scored.jsonl", [[PY, "filter.py", "out/synth"]]),
    ("train", "out/run/lightning_logs/version_0/checkpoints/last.ckpt", [[PY, "train.py"]]),
    ("train", "out/tutur.onnx", [[PY, "export.py"]]),
    ("train", "out/eval/summary.md", [[PY, "eval.py"]]),
]


def smoke_copy():
    root = ROOT / "smoke"
    shutil.rmtree(root, ignore_errors=True)
    files = subprocess.run(["git", "ls-files", "text", "speech", "train"], cwd=ROOT, capture_output=True, text=True)
    for f in files.stdout.split():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, root / f)
    (root / "text/sentences.jsonl").unlink()
    (ROOT / "speech/data").mkdir(exist_ok=True)
    (root / "speech/data").symlink_to(ROOT / "speech/data")
    for f in ["text/test.txt", "text/hard.jsonl"]:
        (root / f).write_text("".join((root / f).read_text().splitlines(keepends=True)[:6]))
    os.environ["EPOCHS"] = "1"
    return root


root = smoke_copy() if SMOKE else ROOT
for folder, output, commands in STEPS:
    if (root / folder / output).exists():
        print(f"skip {folder}/{output}")
        continue
    for cmd in commands:
        print(f"==> {folder}: {' '.join(cmd[1:])}", flush=True)
        subprocess.run(cmd, cwd=root / folder, check=True)

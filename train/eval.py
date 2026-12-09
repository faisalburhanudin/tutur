"""Speak the test sentences (3 samples each) and text/hard.jsonl with a Piper voice, score them with
speech/filter.py, measure speaker similarity, silence, clipping, loudness, and CPU speed, then write the report.

Usage: eval.py [MODEL.onnx]
"""

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import report
import soundfile as sf
import torch
from faster_whisper.vad import VadOptions, get_speech_timestamps
from piper.phoneme_ids import phonemes_to_ids
from piper.phonemize_espeak import EspeakPhonemizer
from transformers import AutoFeatureExtractor, WavLMForXVector

MODEL = sys.argv[1] if len(sys.argv) > 1 else "out/tutur.onnx"
OUT = Path(os.environ.get("EVAL_DIR", "out/eval"))
SPEECH = Path("../speech")
TEACHER = SPEECH / "out/synth"
SAMPLES = 3
SCALES = np.array([0.667, 1.0, 0.8], dtype=np.float32)
SV = "microsoft/wavlm-base-plus-sv"


class Piper:
    def __init__(self, threads):
        self.cfg = json.loads(Path(MODEL + ".json").read_text())
        self.phonemizer = EspeakPhonemizer()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(MODEL, opts, providers=["CPUExecutionProvider"])

    def __call__(self, text, sid):
        """One call per sentence, as in the web demo. Returns audio and ms until the first sentence is ready."""
        t = time.perf_counter()
        chunks, first_ms = [], None
        for sentence in self.phonemizer.phonemize("id", text):
            ids = phonemes_to_ids(sentence, self.cfg["phoneme_id_map"])
            feed = {
                "input": np.array([ids], dtype=np.int64),
                "input_lengths": np.array([len(ids)], dtype=np.int64),
                "scales": SCALES,
                "sid": np.array([sid], dtype=np.int64),
            }
            chunks.append(self.sess.run(None, feed)[0].squeeze())
            first_ms = first_ms or (time.perf_counter() - t) * 1000
        return np.concatenate(chunks), first_ms


def synthesize():
    """Test sentences: sample 1 runs on 1 thread, the others on 4."""
    piper = {1: Piper(1), 4: Piper(4)}
    cfg = piper[4].cfg
    sr = cfg["audio"]["sample_rate"]
    voices = sorted(cfg["speaker_id_map"], key=cfg["speaker_id_map"].get)
    test = [
        {"set": "test", "text": line.strip()}
        for line in Path("../text/test.txt").read_text().splitlines()
        if line.strip()
    ]
    hard = [json.loads(line) for line in Path("../text/hard.jsonl").read_text().splitlines()]
    items = [dict(r, sample=k) for r in test for k in range(SAMPLES)] + [dict(r, sample=0) for r in hard]

    (OUT / "wavs").mkdir(parents=True, exist_ok=True)
    (OUT / "voices").mkdir(exist_ok=True)
    for v in voices:
        if not (OUT / "voices" / f"{v}.wav").exists():
            os.symlink((SPEECH / "out/train/voices" / f"{v}.wav").resolve(), OUT / "voices" / f"{v}.wav")

    piper[4]("Halo.", 0)
    rows = []
    for i, r in enumerate(items):
        voice = voices[(i // SAMPLES if r["set"] == "test" else i) % len(voices)]
        sid = cfg["speaker_id_map"][voice]
        threads = 1 if r["set"] == "test" and r["sample"] == 1 else 4
        t = time.perf_counter()
        audio, first_ms = piper[threads](r["text"], sid)
        rtf = (time.perf_counter() - t) / (len(audio) / sr)
        path = (OUT / "wavs" / f"{i:04d}.wav").resolve()
        sf.write(path, audio, sr)
        rows.append(dict(r, voice=voice, sid=sid, audio=str(path), threads=threads, first_ms=first_ms, rtf=rtf))
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


class Speakers:
    def __init__(self):
        self.fe = AutoFeatureExtractor.from_pretrained(SV)
        self.model = WavLMForXVector.from_pretrained(SV).eval()

    def __call__(self, path):
        # One clip at a time: padding in a batch changes the embedding.
        x = self.fe(librosa.load(path, sr=16000)[0], sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            return torch.nn.functional.normalize(self.model(**x).embeddings[0], dim=0).numpy()


def measure(folder, base, embed):
    rows = [json.loads(line) for line in (folder / "scored.jsonl").read_text().splitlines()]
    refs = {v: embed(folder / "voices" / f"{v}.wav") for v in {r["voice"] for r in rows}}
    embs = []
    for r in rows:
        r["audio"] = str((base / r["audio"]).resolve())
        raw = sf.read(r["audio"])[0]
        audio = librosa.load(r["audio"], sr=16000)[0]
        speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300))
        gaps = [(b["start"] - a["end"]) / 16000 for a, b in itertools.pairwise(speech)]
        embs.append(embed(r["audio"]))
        r.update(
            lead=speech[0]["start"] / 16000 if speech else len(audio) / 16000,
            trail=(len(audio) - speech[-1]["end"]) / 16000 if speech else 0.0,
            max_gap=max(gaps, default=0.0),
            clipped=float(np.mean(np.abs(raw) >= 0.99)),
            loud=float(20 * np.log10(np.sqrt(np.mean(raw**2)) + 1e-9)),
            sim=float(embs[-1] @ refs[r["voice"]]),
        )
    for v in refs:
        idx = [i for i, r in enumerate(rows) if r["voice"] == v]
        e = np.stack([embs[i] for i in idx])
        within = ((e @ e.T).sum(1) - 1) / max(len(idx) - 1, 1)
        for i, w in zip(idx, within):
            rows[i]["sim_within"] = float(w)
    return rows


def main():
    synthesize()
    subprocess.run([sys.executable, str(SPEECH / "filter.py"), str(OUT)], check=True)
    embed = Speakers()
    results = {"piper": measure(OUT, Path("."), embed)}
    if (TEACHER / "scored.jsonl").exists():
        results["teacher"] = measure(TEACHER, SPEECH, embed)
    for name, rows in results.items():
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    meta = {"model": Path(MODEL).name, "mb": Path(MODEL).stat().st_size / 1e6, "cpus": os.cpu_count()}
    (OUT / "meta.json").write_text(json.dumps(meta))
    report.main()


if __name__ == "__main__":
    main()

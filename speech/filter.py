"""Score each clip (accent, CER, WER, pitch) and keep the good ones."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import jiwer
import librosa
import numpy as np
from faster_whisper import WhisperModel
from num2words import num2words


def spell_numbers(s):
    """Write numbers as Indonesian words. Whisper often writes "jam tiga" as "jam 3", or the reverse."""
    s = re.sub(r"Rp\s?([\d.]+)", r"\1 rupiah", s)
    s = re.sub(r"\d{1,3}(?:\.\d{3})+\b", lambda m: m[0].replace(".", ""), s)  # 17.000
    s = re.sub(r"\b(\d{1,2})[.:](\d{2})\b", lambda m: m[1] + ("" if m[2] == "00" else " " + m[2]), s)  # 09.30
    s = re.sub(r"(\d)\s?-\s?(\d)", r"\1 sampai \2", s)  # 3-7
    return re.sub(r"\d+", lambda m: " " + num2words(int(m[0]), lang="id") + " ", s)


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", spell_numbers(s).lower()).split())


def repeats(ref, hyp):
    """Words heard more often than written: word 3-grams that occur 2+ times in the transcript."""
    grams = [Counter(zip(w, w[1:], w[2:])) for w in (ref.split(), hyp.split())]
    return sum(c - grams[0][g] for g, c in grams[1].items() if c > max(1, grams[0][g]))


def median_f0(audio):
    """Typical pitch in Hz, from voiced frames only. NaN if the clip has no voice."""
    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=450, sr=16000)
    return float(np.nanmedian(f0[voiced])) if voiced.any() else float("nan")


def main():
    out = Path(sys.argv[1])
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    ref_f0 = {v.stem: median_f0(librosa.load(v, sr=16000)[0]) for v in (out / "voices").glob("*.wav")}
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    for r in rows:
        audio = librosa.load(r["audio"], sr=16000)[0]
        p = dict(model.detect_language(audio)[2])
        r["id_share"] = p.get("id", 0.0) / ((p.get("id", 0.0) + p.get("ms", 0.0)) or 1)
        segs, _ = model.transcribe(audio, language="id", beam_size=5)
        r["hyp"] = " ".join(s.text for s in segs).strip()
        ref, hyp = norm(r["text"]), norm(r["hyp"]) or "-"
        words = jiwer.process_words(ref, hyp)
        r["cer"] = jiwer.cer(ref, hyp)
        r.update(wer=words.wer, deleted=words.deletions, inserted=words.insertions, repeats=repeats(ref, hyp))
        r["f0_ratio"] = median_f0(audio) / ref_f0[r["voice"]]
        # Good clones stay within 0.84-1.2x the reference pitch. A female voice that collapsed to male fell to 0.5-0.6x.
        r["passed"] = r["id_share"] >= 0.9 and r["cer"] <= 0.1 and 0.8 <= r["f0_ratio"] <= 1.25
        print(f"{r['audio']} id_share={r['id_share']:.2f} cer={r['cer']:.2f} f0_ratio={r['f0_ratio']:.2f}", flush=True)

    kept = [r for r in rows if r["passed"]]
    for name, part in [("scored", rows), ("filtered", kept)]:
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
    print(f"kept {len(kept)}/{len(rows)}")


if __name__ == "__main__":
    main()

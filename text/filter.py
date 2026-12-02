"""Filter generated sentences (rules, near-duplicates, LLM judge) and add the good ones to sentences.jsonl."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from vllm import LLM, SamplingParams

MODEL = "GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct"
MIN_WORDS, MAX_WORDS = 3, 25
MAX_SIM = 0.8  # char n-gram cosine; above this two sentences only swap a name or a number
MIN_JUDGE = 0.9
TEST_SET = "test.txt"
OUT = "sentences.jsonl"

JUDGE = """Apakah kalimat berikut masuk akal, lengkap, dan wajar diucapkan oleh orang Indonesia?
Kalimat: "{s}"
Jawab hanya dengan "Ya" atau "Tidak"."""


def rule_reason(s):
    n = len(s.split())
    if not MIN_WORDS <= n <= MAX_WORDS:
        return "length"
    if re.search(r"[/()\[\]*#_@<>{}|~^=+]", s):
        return "symbol"
    if re.search(r"XXX|xxx|\.\.\.", s):
        return "placeholder"
    if re.search(r"[^\x00-\x7F‘’“”–—éÉ]", s):
        return "non_latin"
    if not re.search(r"[.!?]$", s.rstrip('"”')):
        return "no_end"
    return None


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def near_dups(texts, n_ref):
    """Index of every sentence after n_ref that is too close to an earlier one."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(texts)
    X = vec.transform(texts)
    drop = set()
    for start in range(n_ref, len(texts), 2000):
        block = range(start, min(start + 2000, len(texts)))
        sims = (X[list(block)] @ X.T).toarray()
        for row, i in enumerate(block):
            sims[row, i:] = 0  # only compare with earlier sentences
            if any(j not in drop for j in np.nonzero(sims[row] >= MAX_SIM)[0]):
                drop.add(i)
    return drop


def judge(texts):
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=512, gpu_memory_utilization=0.92)
    msgs = [[{"role": "user", "content": JUDGE.format(s=s)}] for s in texts]
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=1, logprobs=20))
    scores = []
    for o in outs:
        ya = tidak = 0.0
        for v in o.outputs[0].logprobs[0].values():
            # "Ya", " ya", "YA" are separate tokens; add them up.
            word = v.decoded_token.strip().lower()
            ya += np.exp(v.logprob) * (word == "ya")
            tidak += np.exp(v.logprob) * (word == "tidak")
        scores.append(ya / (ya + tidak) if ya + tidak else 0.0)
    return scores


def main():
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    ref = [line.strip() for line in Path(TEST_SET).read_text().splitlines() if line.strip()]
    ref += [json.loads(line)["text"] for line in Path(OUT).read_text().splitlines()] if Path(OUT).exists() else []
    reasons = Counter()

    seen, clean = set(), []
    for r in rows:
        r["text"] = " ".join(r["text"].strip().strip('"').split())
        why = (
            rule_reason(r["text"])
            or ("no_number" if r["category"] == "angka" and not re.search(r"\d|\b[A-Z]{2,}\b", r["text"]) else None)
            or ("exact_dup" if norm(r["text"]) in seen else None)
        )
        if why:
            reasons[why] += 1
            continue
        seen.add(norm(r["text"]))
        clean.append(r)

    drop = near_dups(ref + [r["text"] for r in clean], len(ref))
    reasons["near_dup"] = len(drop)
    clean = [r for i, r in enumerate(clean) if i + len(ref) not in drop]

    for r, score in zip(clean, judge([r["text"] for r in clean])):
        r["judge"] = round(float(score), 3)
    kept = [r for r in clean if r["judge"] >= MIN_JUDGE]
    reasons["nonsense"] = len(clean) - len(kept)

    with open(OUT, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    print(f"added {len(kept)}/{len(rows)} to {OUT}; dropped {dict(reasons)}")


if __name__ == "__main__":
    main()

"""Write out/eval/summary.md from the results of eval.py."""

import os
import json
from pathlib import Path

import pandas as pd

OUT = Path(os.environ.get("EVAL_DIR", "out/eval"))


def quality(df):
    by_sample = df.groupby("sample")
    passes = by_sample["passed"].sum()
    digits = df[df["text"].str.contains(r"\d")]
    spread = f" ({passes.min()}–{passes.max()})" if len(passes) > 1 else ""
    return {
        "Pass": f"{passes.mean():.0f}{spread}/{by_sample.size().iloc[0]}",
        "CER": df["cer"].mean(),
        "WER": df["wer"].mean(),
        "Deleted words": df["deleted"].mean(),
        "Inserted words": df["inserted"].mean(),
        "Digits pass": f"{digits['passed'].sum() / len(passes):.0f}/{len(digits) // len(passes)}",
        "Speaker sim": df["sim"].mean(),
        "Clips with repeats": (df["repeats"] > 0).sum(),
        "Pause > 1 s": (df["max_gap"] > 1).sum(),
        "Silence > 0.5 s at start/end": ((df["lead"] > 0.5) | (df["trail"] > 0.5)).sum(),
        "Clipped": (df["clipped"] > 0.001).sum(),
    }


def p(q):
    return lambda s: s.quantile(q)


def main():
    meta = json.loads((OUT / "meta.json").read_text())
    piper = pd.read_json(OUT / "piper.jsonl", lines=True)
    piper["words"] = piper["text"].str.split().str.len()
    test = piper[piper["set"] == "test"]
    rows = {"Piper": quality(test)}
    if (OUT / "teacher.jsonl").exists():
        rows = {
            "Teacher (VoxCPM2, 42 voices)": quality(pd.read_json(OUT / "teacher.jsonl", lines=True).assign(sample=0))
        } | rows

    per_voice = test.groupby(["voice", "sid"]).agg(
        pass_=("passed", "sum"),
        clips=("passed", "size"),
        cer=("cer", "mean"),
        sim_to_reference=("sim", "mean"),
        sim_within_voice=("sim_within", "mean"),
        loudness_db=("loud", "mean"),
    )
    hard = (
        piper[piper["set"] != "test"]
        .groupby("set", sort=False)
        .agg(
            pass_=("passed", "sum"),
            clips=("passed", "size"),
            cer=("cer", "mean"),
            wer=("wer", "mean"),
            deleted=("deleted", "sum"),
            inserted=("inserted", "sum"),
            pauses_over_1s=("max_gap", lambda s: (s > 1).sum()),
        )
    )
    piper["input"] = pd.cut(piper["words"], [0, 8, 16, 40, 10**6], labels=["≤ 8 words", "9–16", "17–40", "> 40"])
    speed = piper.groupby(["input", "threads"], observed=True).agg(
        clips=("rtf", "size"),
        rtf_p50=("rtf", p(0.5)),
        rtf_p95=("rtf", p(0.95)),
        first_audio_ms_p50=("first_ms", p(0.5)),
        first_audio_ms_p95=("first_ms", p(0.95)),
    )
    worst = piper.nlargest(10, "cer")[["audio", "set", "voice", "cer", "text", "hyp"]]
    worst["audio"] = worst["audio"].map(lambda a: Path(a).name)

    md = [
        f"# Evaluation: `{meta['model']}`",
        "",
        f"{test['text'].nunique()} test sentences, {test['sample'].nunique()} samples each for Piper, one for the teacher. "
        + "Pass: `id_share` >= 0.9, CER <= 0.1, "
        + "pitch 0.8–1.25× the reference.",
        "",
        pd.DataFrame(rows).T.to_markdown(floatfmt=".3f"),
        "",
        "## Per voice (test set)",
        "",
        per_voice.to_markdown(floatfmt=".3f"),
        "",
        "## Hard sets (`text/hard.jsonl`, one sample each)",
        "",
        hard.to_markdown(floatfmt=".3f"),
        "",
        f"## Speed (onnxruntime CPU, one call per sentence, {meta['cpus']} logical CPUs, model {meta['mb']:.1f} MB)",
        "",
        speed.to_markdown(floatfmt=".3f"),
        "",
        "## Worst clips",
        "",
        worst.to_markdown(index=False, floatfmt=".2f"),
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

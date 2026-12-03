# Tutur: Indonesian TTS

Demo: https://faisalburhanudin.github.io/tutur/ · Model: [v1 release](https://github.com/faisalburhanudin/tutur/releases/tag/v1)

Fast TTS that runs on CPU: faster than real time, with a short wait before the
first sound.

```sh
nix develop -c uv run pipeline.py   # text → speech → Piper voice → evaluation; rerun to resume
```

## Data

All training speech is synthetic.

- **Text** (`text/`): Sahabat-AI writes Indonesian sentences: everyday,
  formal, slang, English mix, numbers, words that differ from Malay
  (mobil/kereta, kantor/pejabat, uang/wang), questions.
- **Speech** (`speech/`): VoxCPM2 clones a native Indonesian reference
  (6–12 s, audio only), cfg 2.0, 10 steps.
  - 20 speakers from FLEURS Indonesian (9 male, 11 female, CC-BY 4.0).
  - 22 female speakers from Common Voice 19 and LibriVox Indonesia (CC0).
- **Filter:** keep a clip if `id_share` >= 0.9, CER <= 0.1, and its pitch is
  0.8–1.25× the reference pitch.

## Model

Piper medium (VITS), fine-tuned from Piper's LibriTTS-R checkpoint (CC BY 4.0)
on 4 voices, exported to ONNX with int8 weights (`train/`).

## Evaluation

234 held-out sentences (`text/test.txt`), spoken by the model and by the
teacher (`train/eval.py`).

- Accent: Whisper large-v3 `id_share` = p(id) / (p(id) + p(ms)).
- Intelligibility: CER with Whisper forced to Indonesian.
- Pass: `id_share` >= 0.9, CER <= 0.1, pitch 0.8–1.25× the reference.
- Speed: real-time factor on CPU, including the browser.

## License

[CC BY 4.0](LICENSE). Based on Piper's LibriTTS-R checkpoint (CC BY 4.0).

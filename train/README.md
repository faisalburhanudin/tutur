# train

Piper medium voice, fine-tuned from Piper's LibriTTS-R checkpoint (CC BY 4.0)
on the filtered VoxCPM2 clips of 4 voices, each scaled to -20 dB RMS:
`1467_2394` (male), `1271_1831`, `lv_2814`, `lv_3205` (female).

```sh
uv run train.py    # 600 epochs, ~7.5 h on an RTX 3090
uv run export.py   # out/tutur.onnx (int8 weights) + out/tutur.onnx.json
uv run eval.py     # out/eval/summary.md: pass, CER, digits, per voice, loudness, CPU speed
```

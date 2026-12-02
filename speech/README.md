# speech

Synthetic training speech: VoxCPM2 clones 42 reference voices, then a filter keeps the good clips.

```sh
uv run download.py                                     # reference voices into data/
uv run generate.py ../text/sentences.jsonl out/train   # out/train/manifest.jsonl; rerun skips existing clips
uv run filter.py out/train                             # out/train/filtered.jsonl (train on this) and scored.jsonl
uv run generate.py ../text/test.txt out/synth          # the test sentences: teacher baseline for evaluation
uv run filter.py out/synth
```

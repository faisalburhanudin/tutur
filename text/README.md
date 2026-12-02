# text

Indonesian sentences for the synthetic speech. Sahabat-AI
(`GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct`) writes them, a filter cleans them.

```sh
uv run generate.py 25000 1 raw.jsonl   # N sentences, seed; ~30 min on one RTX 3090
uv run filter.py raw.jsonl             # adds the good ones to sentences.jsonl
```

- `sentences.jsonl`: training sentences (30,139; seeds 0 and 1).
- `test.txt`: 234 held-out test sentences, never used for training.

Mix: everyday 20%, formal 20%, slang 15%, English-mix 15%, numbers 13%,
words that differ from Malay 10%, questions 5%. 3–25 words, median 12.

Filter, in order:

1. Rules: 3–25 words, no symbols or placeholders, ends with `. ! ?`, number
   sentences must contain a digit or an abbreviation.
2. Near-duplicates (char 3–5-gram TF-IDF cosine >= 0.8), also against `test.txt`
   and `sentences.jsonl`.
3. Nonsense: Sahabat-AI answers "does this make sense?". Keep if
   p(Ya) / (p(Ya) + p(Tidak)) >= 0.9.


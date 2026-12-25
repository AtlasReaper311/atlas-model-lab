# Tiny GPT

A character-level GPT written by hand in NumPy: embeddings, pre-norm transformer blocks with causal multi-head attention, a GELU feed-forward layer, a tied output head, cross-entropy, backpropagation, AdamW and sampling. No automatic differentiation and no machine learning library. This is an early step towards the roadmap's Transformer and GPT-2-style stages, not those stages finished.

## What it is trained on

Only the 13 articles published on atlas-systems.uk (`writing/manifest.json`), turned into plain text by `scripts/build_gpt_corpus.py` into `data/corpus.txt` (220,468 letters, 84 distinct characters). No private notes, chats, memory, journals or drafts are read. Because a model this small can repeat its training text, the corpus was scanned for email addresses, IP addresses, key-like strings and credentials before training; the only matches are the public hostname `status.atlas-systems.uk` and ordinary prose about tokens.

Split by whole article, never by random paragraph: the last article is the test text, the second-last is the validation text, and the other eleven are the training text. Validation picks the checkpoint. The test article was read once, at the end.

## Model

159,552 parameters: 3 layers, width 64, 4 heads, feed-forward width 256, context 64 letters. Trained for 3,200 steps (batch 32, peak learning rate 0.003, weight decay 0.1, seed 2026) in about 7 minutes on a 4-core CPU.

## How good it is

Loss is average nats per letter on text the model did not train on. Lower is better.

| Model | Validation article | Test article |
| --- | --- | --- |
| Guessing uniformly | 4.43 | 4.43 |
| Letter frequencies only | 3.10 | 3.09 |
| Letter-pair model | 2.51 | 2.49 |
| Three-letter model | 2.11 | 2.10 |
| Tiny GPT (step 3000) | 1.59 | 1.65 (2.38 bits per letter) |

On text it trained on the GPT scores 1.19, so it has started to fit its training articles more closely than new text. Training past step 3000 makes validation loss rise again. The baselines use add-alpha smoothing with alpha chosen on validation.

## How much it copies

In 24 samples of 300 letters at temperature 0.8, the longest stretch repeated word for word from the training text was 21 letters (median 16), and 0.0% of 24-letter windows appeared in the training text. For reference, real unseen articles share 0.04% of 24-letter windows with the training articles. Temperature 1.0 is in `report.json`. Short repeated runs are mostly common words and phrases the articles share, not memorised paragraphs.

It writes plausible spelling, common words and the rhythm of the articles. It does not know facts, and fluent-looking claims are accidental.

## Reproduce

```text
python scripts/build_gpt_corpus.py PATH_TO_ATLAS_SYSTEMS_CHECKOUT
python scripts/train_gpt.py
python web/tiny-gpt/build.py
node web/tiny-gpt/check_engine.mjs
```

Training is deterministic for a given machine and NumPy version: a second run reproduced the same losses.

## Files

- `src/atlas_model_lab/tiny_gpt.py`: model, AdamW, baselines, evaluation.
- `tests/test_tiny_gpt.py`: gradient check of every parameter against finite differences, causality, optimiser and baseline tests.
- `models/tiny-gpt/`: `final.npz` (chosen checkpoint), `snapshots.npz` (float16 weights through training), `samples.json` (text written at each stage), `report.json` (all numbers above plus the full loss curve).
- `web/tiny-gpt/`: self-contained preview page. `engine.js` runs the same arithmetic in the browser and `check_engine.mjs` confirms it matches NumPy (largest difference about 1e-5, from float16 weights). `index.html` is generated and is a private preview, not published.

## Gradient checker fix

Writing the gradient check exposed a bug in `finite_difference_gradient`: it left each element shifted by minus epsilon while it measured the next ones, so errors grew with epsilon. It now restores each element straight away, with a regression test. Existing tests used a tiny epsilon and did not notice.

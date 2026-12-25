"""Train the tiny character-level GPT on Atlas's published writing, then evaluate it honestly.

Usage:
    python scripts/train_gpt.py [--corpus data/corpus.txt] [--out models/tiny-gpt]
                                [--steps 3200] [--seed 2026]

Text split (by whole article, never by random paragraph, so held-out text is genuinely new):
    train = all articles except the last two,  validation = second-last,  test = last.
Validation picks the checkpoint. The test article is read once, at the end.
Writes final.npz, snapshots.npz (float16 weights through training), samples.json and
report.json into ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from atlas_model_lab.tiny_gpt import (
    AdamW,
    CharVocab,
    GPTConfig,
    NGramBaseline,
    TinyGPT,
    batches,
    clip_gradients,
    heldout_loss,
    learning_rate,
)

SNAPSHOT_STEPS = (0, 20, 50, 100, 200, 350, 600, 1000, 1500, 2200, 3000, 3200)
PROMPTS = ("The ", "Ramone ", "SPECULAR-CORE ", "The problem was ")
SAMPLE_CHARS = 220
EVAL_EVERY = 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--out", type=Path, default=Path("models/tiny-gpt"))
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = args.corpus.read_bytes()
    text = raw.decode("utf-8")
    articles = text.strip("\n").split("\n\n\n")
    train_text = "\n\n\n".join(articles[:-2]) + "\n"
    val_text, test_text = articles[-2], articles[-1]
    vocab = CharVocab(text)
    train, val, test = (vocab.encode(t) for t in (train_text, val_text, test_text))
    print(f"train {len(train)} val {len(val)} test {len(test)} chars, vocab {len(vocab)}")

    config = GPTConfig(
        vocab_size=len(vocab),
        context=args.context,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        d_ff=4 * args.d_model,
    )
    model = TinyGPT(config, seed=args.seed)
    optimiser = AdamW(model.params, weight_decay=args.weight_decay)
    stream = batches(
        train, batch_size=args.batch, context=config.context, rng=np.random.default_rng(args.seed)
    )
    snapshot_steps = {s for s in SNAPSHOT_STEPS if s <= args.steps} | {args.steps}
    train_probe = train[: len(val) * 2]
    print(f"parameters: {model.parameter_count()}")

    snapshots: dict[str, Any] = {}
    samples: list[dict[str, Any]] = []
    curve: list[dict[str, float]] = []
    best = (float("inf"), 0)
    best_state = model.state()
    started = time.time()

    def record(step: int, running: float) -> None:
        nonlocal best, best_state
        v = heldout_loss(model, val)
        t = heldout_loss(model, train_probe)
        curve.append({"step": step, "running_train": running, "train": t, "val": v})
        if v < best[0]:
            best, best_state = (v, step), model.state()
        print(
            f"step {step:5d}  train {t:.3f}  val {v:.3f}  {time.time() - started:6.0f}s", flush=True
        )
        if step in snapshot_steps:
            for name, value in model.params.items():
                snapshots[f"s{step}/{name}"] = value.astype(np.float16)
            rng = np.random.default_rng(args.seed + step)
            outputs = {}
            for prompt in PROMPTS:
                ids = model.generate(vocab.encode(prompt), SAMPLE_CHARS, rng=rng, temperature=0.8)
                outputs[prompt] = vocab.decode(ids)
            samples.append({"step": step, "train_loss": t, "val_loss": v, "samples": outputs})

    running = float("nan")
    record(0, running)
    for step in range(1, args.steps + 1):
        inputs, targets = next(stream)
        loss, grads = model.loss_and_grads(inputs, targets)
        clip_gradients(grads, 1.0)
        rate = learning_rate(step - 1, total=args.steps, peak=args.lr, warmup=100)
        optimiser.step(model.params, grads, rate)
        running = loss if step == 1 else 0.98 * running + 0.02 * loss
        if step % EVAL_EVERY == 0 or step in snapshot_steps:
            record(step, running)
    elapsed = time.time() - started

    final_state = model.state()
    model.load_state(best_state)
    best_step = best[1]
    print(f"best validation step {best_step} ({best[0]:.3f}); reading the test article once")
    test_loss = heldout_loss(model, test)
    val_loss = heldout_loss(model, val)
    train_loss = heldout_loss(model, train_probe)

    baselines = {}
    for order, name in ((1, "unigram"), (2, "letter_pair"), (3, "letter_triple")):
        alphas = (0.01, 0.03, 0.1, 0.3, 1.0)
        fits = [(NGramBaseline(train, len(vocab), order=order, alpha=a), a) for a in alphas]
        chosen, alpha = min(fits, key=lambda f: f[0].loss(val))
        baselines[name] = {
            "alpha_chosen_on_validation": alpha,
            "val": chosen.loss(val),
            "test": chosen.loss(test),
        }

    memo = memorisation(model, vocab, train_text, val_text, test_text, args.seed)

    np.savez(
        args.out / "final.npz",
        **model.params,
        __vocab=np.array(vocab.characters),
        __config=np.array(json.dumps(config.to_dict())),
        __step=np.array(best_step),
    )
    np.savez_compressed(
        args.out / "snapshots.npz",
        **snapshots,
        __vocab=np.array(vocab.characters),
        __config=np.array(json.dumps(config.to_dict())),
    )
    (args.out / "samples.json").write_text(
        json.dumps({"prompts": list(PROMPTS), "temperature": 0.8, "snapshots": samples}, indent=1)
        + "\n",
        encoding="utf-8",
    )
    report = {
        "what": "Tiny character-level GPT, NumPy only, trained on published atlas-systems articles",
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "chars": {"train": len(train), "validation": len(val), "test": len(test)},
        "vocab_size": len(vocab),
        "config": config.to_dict(),
        "parameters": model.parameter_count(),
        "training": {
            "steps": args.steps,
            "batch": args.batch,
            "peak_lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "seconds": round(elapsed, 1),
            "checkpoint_chosen_on_validation": best_step,
        },
        "loss_nats_per_char": {
            "train": train_loss,
            "validation": val_loss,
            "test": test_loss,
            "uniform_guess": float(np.log(len(vocab))),
        },
        "bits_per_char_test": test_loss / float(np.log(2)),
        "baselines_nats_per_char": baselines,
        "memorisation": memo,
        "curve": curve,
        "final_step_losses_not_chosen": {"step": args.steps},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    del final_state
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("loss_nats_per_char", "baselines_nats_per_char", "memorisation")
            },
            indent=1,
        )
    )


def _longest_copied_run(sample: str, source: str) -> int:
    """Length of the longest stretch of ``sample`` found verbatim inside ``source``."""

    best, i = 0, 0
    while i < len(sample):
        length = max(best + 1, 1)
        if i + length > len(sample):
            break
        if sample[i : i + length] in source:
            while i + length < len(sample) and sample[i : i + length + 1] in source:
                length += 1
            best = length
        i += 1
    return best


def _window_overlap(sample: str, source: str, width: int) -> float:
    windows = [sample[i : i + width] for i in range(0, len(sample) - width + 1)]
    return sum(w in source for w in windows) / len(windows)


def memorisation(
    model: TinyGPT,
    vocab: CharVocab,
    train_text: str,
    val_text: str,
    test_text: str,
    seed: int,
    *,
    n_samples: int = 24,
    temperatures: tuple[float, ...] = (0.8, 1.0),
) -> dict[str, Any]:
    """How much generated text is copied word for word from the training text."""

    rng = np.random.default_rng(seed + 99)
    starts = rng.integers(0, len(train_text) - 8, size=n_samples)
    out: dict[str, Any] = {}
    for temperature in temperatures:
        runs, o24, o40 = [], [], []
        for s in starts:
            prompt = train_text[int(s) : int(s) + 6]
            ids = model.generate(vocab.encode(prompt), 300, rng=rng, temperature=temperature)
            text = vocab.decode(ids)[6:]
            runs.append(_longest_copied_run(text, train_text))
            o24.append(_window_overlap(text, train_text, 24))
            o40.append(_window_overlap(text, train_text, 40))
        out[f"temperature_{temperature}"] = {
            "samples": len(starts),
            "chars_each": 300,
            "longest_copied_run_median": int(np.median(runs)),
            "longest_copied_run_max": int(max(runs)),
            "share_of_24_char_windows_in_training_text": float(np.mean(o24)),
            "share_of_40_char_windows_in_training_text": float(np.mean(o40)),
        }
    held = val_text + "\n" + test_text
    out["reference_real_unseen_articles"] = {
        "note": "the same measure on the real, held-out articles, to show natural overlap "
        "from shared phrases between articles",
        "share_of_24_char_windows_in_training_text": _window_overlap(held, train_text, 24),
        "share_of_40_char_windows_in_training_text": _window_overlap(held, train_text, 40),
    }
    return out


if __name__ == "__main__":
    main()

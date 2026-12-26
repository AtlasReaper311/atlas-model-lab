"""Two-stage tiny GPT: learn English from public-domain books, then learn Atlas's articles.

Stage 1 (pretrain): public-domain prose from build_english_corpus.py.
Stage 2 (fine-tune): the published atlas-systems articles, split exactly as in train_gpt.py
(train = all but the last two articles, validation = second-last, test = last).
The English validation book picks nothing; the Atlas validation article picks the stage 2
checkpoint; the Atlas test article is read once, at the very end.

Usage: python scripts/train_gpt_v2.py [--out models/tiny-gpt-v2] [--pre-steps 5000]
                                      [--tune-steps 800] [--resume]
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
from build_english_corpus import fetch
from train_gpt import PROMPTS, SAMPLE_CHARS, memorisation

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

PRE_SNAPSHOTS = (600, 5000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/english"))
    parser.add_argument("--out", type=Path, default=Path("models/tiny-gpt-v2"))
    parser.add_argument("--state", type=Path, default=Path(".cache/gpt-v2-state.npz"))
    parser.add_argument("--pre-steps", type=int, default=5000)
    parser.add_argument("--tune-steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.state.parent.mkdir(parents=True, exist_ok=True)
    pre_snaps = {s for s in PRE_SNAPSHOTS if s < args.pre_steps} | {args.pre_steps}

    english_train, english_val, english_sha = fetch(args.cache)
    raw = args.corpus.read_bytes()
    atlas = raw.decode("utf-8")
    articles = atlas.strip("\n").split("\n\n\n")
    atlas_train_text = "\n\n\n".join(articles[:-2]) + "\n"
    atlas_val_text, atlas_test_text = articles[-2], articles[-1]

    vocab = CharVocab("".join(chr(c) for c in range(32, 127)) + "\n")
    enc = vocab.encode
    e_train, e_val = enc(english_train), enc(english_val)
    a_train, a_val, a_test = enc(atlas_train_text), enc(atlas_val_text), enc(atlas_test_text)
    print(
        f"english {len(e_train):,} (+{len(e_val):,} val), atlas {len(a_train):,} train", flush=True
    )

    config = GPTConfig(
        vocab_size=len(vocab), context=128, d_model=128, n_heads=4, n_layers=4, d_ff=512
    )
    model = TinyGPT(config, seed=args.seed)
    optimiser = AdamW(model.params, weight_decay=0.1)
    print(f"parameters: {model.parameter_count():,}", flush=True)

    snapshots: dict[str, Any] = {}
    samples: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    started = time.time()
    done = 0

    def snap(label: str, step: int, stage: str) -> None:
        for name, value in model.params.items():
            snapshots[f"{label}/{name}"] = value.astype(np.float16)
        rng = np.random.default_rng(args.seed + step)
        outputs = {}
        for prompt in PROMPTS:
            ids = model.generate(enc(prompt), SAMPLE_CHARS, rng=rng, temperature=0.8)
            outputs[prompt] = vocab.decode(ids)
        samples.append({"label": label, "stage": stage, "step": step, "samples": outputs})

    if args.resume and args.state.exists():
        saved = np.load(args.state, allow_pickle=False)
        model.load_state({k: saved[f"p/{k}"] for k in model.params})
        optimiser.m = {k: saved[f"m/{k}"] for k in model.params}
        optimiser.v = {k: saved[f"v/{k}"] for k in model.params}
        optimiser.t = int(saved["t"])
        done = int(saved["step"])
        curve = json.loads(str(saved["curve"]))
        for label in [k for k in saved.files if k.startswith("snap/")]:
            snapshots[label[5:]] = saved[label]
        samples = json.loads(str(saved["samples"]))
        print(f"resumed at pretrain step {done}", flush=True)

    # ---------------- stage 1: pretrain on English ----------------
    stream = batches(
        e_train,
        batch_size=args.batch,
        context=config.context,
        rng=np.random.default_rng(args.seed + done),
    )
    running = float("nan")
    for step in range(done + 1, args.pre_steps + 1):
        inputs, targets = next(stream)
        loss, grads = model.loss_and_grads(inputs, targets)
        clip_gradients(grads, 1.0)
        optimiser.step(
            model.params,
            grads,
            learning_rate(step - 1, total=args.pre_steps, peak=2e-3, warmup=200),
        )
        running = loss if np.isnan(running) else 0.98 * running + 0.02 * loss
        if step % 250 == 0 or step in pre_snaps:
            ev, av = heldout_loss(model, e_val), heldout_loss(model, a_val)
            curve.append(
                {
                    "stage": "english",
                    "step": step,
                    "running_train": running,
                    "english_val": ev,
                    "atlas_val": av,
                }
            )
            print(
                f"pre {step:5d} train {running:.3f} english-val {ev:.3f} atlas-val {av:.3f} "
                f"{time.time() - started:6.0f}s",
                flush=True,
            )
            if step in pre_snaps:
                snap(f"pre{step}", step, "English only")
        if step % 500 == 0 or step == args.pre_steps:
            np.savez(
                args.state,
                step=step,
                t=optimiser.t,
                curve=json.dumps(curve),
                samples=json.dumps(samples),
                **{f"p/{k}": v for k, v in model.params.items()},
                **{f"m/{k}": v for k, v in optimiser.m.items()},
                **{f"v/{k}": v for k, v in optimiser.v.items()},
                **{f"snap/{k}": v for k, v in snapshots.items()},
            )
    pretrained = model.state()
    pre_atlas_val = heldout_loss(model, a_val)
    pre_atlas_test_unused = None  # test text is not touched before the end
    del pre_atlas_test_unused

    # ---------------- stage 2: fine-tune on Atlas's articles ----------------
    optimiser = AdamW(model.params, weight_decay=0.1)
    stream = batches(
        a_train,
        batch_size=args.batch,
        context=config.context,
        rng=np.random.default_rng(args.seed + 7),
    )
    best = (pre_atlas_val, 0)
    best_state = model.state()
    for step in range(1, args.tune_steps + 1):
        inputs, targets = next(stream)
        loss, grads = model.loss_and_grads(inputs, targets)
        clip_gradients(grads, 1.0)
        optimiser.step(
            model.params,
            grads,
            learning_rate(step - 1, total=args.tune_steps, peak=4e-4, warmup=30),
        )
        running = 0.98 * running + 0.02 * loss
        if step % 50 == 0:
            av, ev = heldout_loss(model, a_val), heldout_loss(model, e_val)
            curve.append(
                {
                    "stage": "atlas",
                    "step": step,
                    "running_train": running,
                    "english_val": ev,
                    "atlas_val": av,
                }
            )
            print(
                f"tune {step:4d} train {running:.3f} atlas-val {av:.3f} english-val {ev:.3f} "
                f"{time.time() - started:6.0f}s",
                flush=True,
            )
            if av < best[0]:
                best, best_state = (av, step), model.state()
    model.load_state(best_state)
    tuned_step = best[1]
    snap("tuned", tuned_step, "English, then Atlas's articles")
    print(
        f"fine-tune best at step {tuned_step} ({best[0]:.3f}); reading test article once",
        flush=True,
    )

    test_loss = heldout_loss(model, a_test)
    val_loss = heldout_loss(model, a_val)
    atlas_train_probe = heldout_loss(model, a_train[: len(a_val) * 2])
    english_val_loss = heldout_loss(model, e_val)
    model.load_state(pretrained)
    pre_test_loss = heldout_loss(model, a_test)
    model.load_state(best_state)

    baselines = {}
    for order, name in ((2, "letter_pair"), (3, "letter_triple")):
        fits = [
            (NGramBaseline(a_train, len(vocab), order=order, alpha=a), a)
            for a in (0.01, 0.03, 0.1, 0.3, 1.0)
        ]
        chosen, alpha = min(fits, key=lambda f: f[0].loss(a_val))
        baselines[name] = {
            "alpha_chosen_on_validation": alpha,
            "val": chosen.loss(a_val),
            "test": chosen.loss(a_test),
        }

    memo_atlas = memorisation(
        model, vocab, atlas_train_text, atlas_val_text, atlas_test_text, args.seed, n_samples=16
    )
    memo_english = memorisation(
        model,
        vocab,
        english_train,
        english_val,
        atlas_test_text,
        args.seed + 1,
        n_samples=16,
        temperatures=(0.8,),
    )

    np.savez(
        args.out / "final.npz",
        **model.params,
        __vocab=np.array(vocab.characters),
        __config=np.array(json.dumps(config.to_dict())),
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
        "what": "Tiny character-level GPT v2: pretrained on public-domain English, fine-tuned on "
        "published atlas-systems articles",
        "english_source": {
            "url": "nltk_data gutenberg.zip",
            "sha256": english_sha,
            "train_books": "see scripts/build_english_corpus.py",
            "chars": len(e_train),
            "validation_book": "carroll-alice",
        },
        "atlas_corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "chars": {
            "atlas_train": len(a_train),
            "atlas_validation": len(a_val),
            "atlas_test": len(a_test),
        },
        "vocab_size": len(vocab),
        "config": config.to_dict(),
        "parameters": model.parameter_count(),
        "training": {
            "pretrain_steps": args.pre_steps,
            "finetune_steps": args.tune_steps,
            "finetune_checkpoint_chosen_on_validation": tuned_step,
            "batch": args.batch,
            "seed": args.seed,
            "seconds": round(time.time() - started, 1),
        },
        "loss_nats_per_char": {
            "atlas_train_probe": atlas_train_probe,
            "atlas_validation": val_loss,
            "atlas_test": test_loss,
            "english_validation_book": english_val_loss,
            "pretrained_only_atlas_validation": pre_atlas_val,
            "pretrained_only_atlas_test": pre_test_loss,
            "uniform_guess": float(np.log(len(vocab))),
        },
        "bits_per_char_test": test_loss / float(np.log(2)),
        "baselines_nats_per_char": baselines,
        "memorisation_vs_atlas_articles": memo_atlas,
        "memorisation_vs_english_books": memo_english,
        "curve": curve,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("loss_nats_per_char", "baselines_nats_per_char")}, indent=1
        )
    )


if __name__ == "__main__":
    main()

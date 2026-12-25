"""Build the old-versus-new comparison page from the two saved training runs.

Usage: python web/tiny-gpt/build_v2.py [--old models/tiny-gpt] [--new models/tiny-gpt-v2]
                                       [--out web/tiny-gpt/index-v2.html]

The old model contributes only its chosen checkpoint. The new model contributes three
stages: early English, English only, and English then the articles. Also writes
check-vectors-v2.json for ``check_engine_v2.mjs``.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from build import param_order

from atlas_model_lab.tiny_gpt import GPTConfig, TinyGPT

HERE = Path(__file__).resolve().parent
CHECK_PROMPT = "The estate "


def encode(weights: dict[str, Any], order: list[str]) -> str:
    return base64.b64encode(b"".join(weights[n].astype("<f2").tobytes() for n in order)).decode()


def logits_for(config: GPTConfig, vocab: str, weights: dict[str, Any]) -> dict[str, Any]:
    model = TinyGPT(config, dtype=np.float32)
    model.load_state({n: w.astype(np.float32) for n, w in weights.items()})
    ids = np.array([vocab.index(c) for c in CHECK_PROMPT], dtype=np.int64)[None, :]
    logits = model.forward(ids, keep_attention=True)[0, -1].astype(np.float64)
    attention = model.last_attention[-1][0, 0, -1]
    return {
        "logits": [round(float(v), 5) for v in logits],
        "attention_last_layer_head0": [round(float(v), 5) for v in attention],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("models/tiny-gpt"))
    parser.add_argument("--new", type=Path, default=Path("models/tiny-gpt-v2"))
    parser.add_argument("--out", type=Path, default=HERE / "index-v2.html")
    args = parser.parse_args()

    r1 = json.loads((args.old / "report.json").read_text(encoding="utf-8"))
    r2 = json.loads((args.new / "report.json").read_text(encoding="utf-8"))
    s1 = json.loads((args.old / "samples.json").read_text(encoding="utf-8"))
    s2 = json.loads((args.new / "samples.json").read_text(encoding="utf-8"))
    a1 = np.load(args.old / "snapshots.npz")
    a2 = np.load(args.new / "snapshots.npz")
    old_step = r1["training"]["checkpoint_chosen_on_validation"]
    pre_steps = r2["training"]["pretrain_steps"]
    tuned_step = r2["training"]["finetune_checkpoint_chosen_on_validation"]

    cfg1 = GPTConfig(**json.loads(str(a1["__config"])))
    cfg2 = GPTConfig(**json.loads(str(a2["__config"])))
    vocab1, vocab2 = str(a1["__vocab"]), str(a2["__vocab"])
    order1, order2 = param_order(cfg1), param_order(cfg2)

    old_w = {n: a1[f"s{old_step}/{n}"] for n in order1}
    vectors = [{"model": "old", "ck": 0, **logits_for(cfg1, vocab1, old_w)}]

    # curve with cumulative x so the two stages sit on one axis
    curve = []
    by_cum: dict[int, dict[str, float]] = {}
    for c in r2["curve"]:
        x = c["step"] if c["stage"] == "english" else pre_steps + c["step"]
        point = {"x": x, "english_val": c["english_val"], "atlas_val": c["atlas_val"]}
        curve.append(point)
        by_cum[x] = point

    samples = {s["label"]: s for s in s2["snapshots"]}
    stages = [
        (f"pre{min(s for s in (600, pre_steps))}", min(600, pre_steps), "English only, early"),
        (f"pre{pre_steps}", pre_steps, "English only, fully read"),
        ("tuned", pre_steps + tuned_step, "Then my articles"),
    ]
    prompt0 = s2["prompts"][0]
    checkpoints = []
    for label, x, title in stages:
        w = {n: a2[f"{label}/{n}"] for n in order2}
        point = by_cum[x]
        s = samples[label]["samples"][prompt0]
        checkpoints.append(
            {
                "title": title,
                "x": x,
                "atlas_val": point["atlas_val"],
                "english_val": point["english_val"],
                "sample_prompt": prompt0,
                "sample_text": s[len(prompt0) :],
                "w": encode(w, order2),
            }
        )
        vectors.append({"model": "new", "ck": len(checkpoints) - 1, **logits_for(cfg2, vocab2, w)})

    old_samples = {s["step"]: s for s in s1["snapshots"]}[old_step]["samples"]
    new_samples = samples["tuned"]["samples"]
    compare = [
        {"prompt": p, "old": old_samples[p][len(p) :], "new": new_samples[p][len(p) :]}
        for p in s2["prompts"]
    ]

    l1, l2 = r1["loss_nats_per_char"], r2["loss_nats_per_char"]
    b2 = r2["baselines_nats_per_char"]
    score = {
        "uniform": l2["uniform_guess"],
        "pair": b2["letter_pair"]["test"],
        "triple": b2["letter_triple"]["test"],
        "old": l1["test"],
        "pretrained": l2["pretrained_only_atlas_test"],
        "new": l2["atlas_test"],
    }
    ma = r2["memorisation_vs_atlas_articles"]["temperature_0.8"]
    me = r2["memorisation_vs_english_books"]["temperature_0.8"]
    ref = r2["memorisation_vs_atlas_articles"]["reference_real_unseen_articles"]
    honest = (
        f"Copying check for the new model: in {ma['samples']} samples the longest stretch repeated "
        f"word for word from my articles was {ma['longest_copied_run_max']} letters, and from the "
        f"English books {me['longest_copied_run_max']} letters. "
        f"{ma['share_of_24_char_windows_in_training_text'] * 100:.1f}% "
        f"of its 24-letter windows appeared in my articles (real unseen articles share "
        f"{ref['share_of_24_char_windows_in_training_text'] * 100:.2f}% with them)."
    )
    gain = (1 - score["new"] / score["old"]) * 100
    not_good = (
        f"What is still not good: it is better, not good. The loss is {gain:.0f}% lower, but "
        f"its sentences still wander, mix up who is doing what, and invent words now and then. "
        f"It has no idea what is true. Its English comes from nineteenth-century novels, so "
        f"it can drift into a storybook voice. It has {r2['parameters']:,} parameters; real "
        f"language models have thousands of times more and read thousands of times more text."
    )
    data = {
        "models": {
            "old": {
                "config": cfg1.to_dict(),
                "vocab": vocab1,
                "params": r1["parameters"],
                "checkpoints": [{"w": encode(old_w, order1)}],
            },
            "new": {
                "config": cfg2.to_dict(),
                "vocab": vocab2,
                "params": r2["parameters"],
                "checkpoints": checkpoints,
            },
        },
        "curve": curve,
        "compare": compare,
        "score": score,
        "oldVal": l1["validation"],
        "pairVal": b2["letter_pair"]["val"],
        "preSteps": pre_steps,
        "englishChars": f"{r2['english_source']['chars'] / 1e6:.1f} million",
        "trainMinutes": round(r2["training"]["seconds"] / 60),
        "honest": honest,
        "notGood": not_good,
    }
    template = (HERE / "template_v2.html").read_text(encoding="utf-8")
    page = template.replace("/*__ENGINE__*/", (HERE / "engine.js").read_text(encoding="utf-8"))
    page = page.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    args.out.write_text(page, encoding="utf-8")
    (HERE / "check-vectors-v2.json").write_text(
        json.dumps(
            {
                "prompt": CHECK_PROMPT,
                "vectors": vectors,
                "configs": {"old": cfg1.to_dict(), "new": cfg2.to_dict()},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

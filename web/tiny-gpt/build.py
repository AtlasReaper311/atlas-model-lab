"""Build the self-contained preview page from the saved training run.

Usage: python web/tiny-gpt/build.py [--run models/tiny-gpt] [--out web/tiny-gpt/index.html]

Reads snapshots.npz, report.json and samples.json, embeds the float16 weights of every
snapshot plus the engine, and also writes check-vectors.json, which the Node check uses to
prove the browser engine gives the same numbers as the NumPy model.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atlas_model_lab.tiny_gpt import GPTConfig, TinyGPT

HERE = Path(__file__).resolve().parent
CHECK_PROMPT = "The estate "


def param_order(config: GPTConfig) -> list[str]:
    names = ["tok_emb", "pos_emb", "lnf_g", "lnf_b"]
    for i in range(config.n_layers):
        names += [
            f"b{i}.{n}"
            for n in (
                "ln1_g",
                "ln1_b",
                "wqkv",
                "bqkv",
                "wo",
                "bo",
                "ln2_g",
                "ln2_b",
                "w1",
                "c1",
                "w2",
                "c2",
            )
        ]
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("models/tiny-gpt"))
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()

    report = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
    samples = json.loads((args.run / "samples.json").read_text(encoding="utf-8"))
    archive = np.load(args.run / "snapshots.npz")
    vocab = str(archive["__vocab"])
    config = GPTConfig(**json.loads(str(archive["__config"])))
    order = param_order(config)
    curve = {c["step"]: c for c in report["curve"]}
    by_step = {s["step"]: s for s in samples["snapshots"]}
    prompt = samples["prompts"][0]

    checkpoints = []
    vectors = []
    for step in sorted(by_step):
        weights = {n: archive[f"s{step}/{n}"] for n in order}
        block = b"".join(weights[n].astype("<f2").tobytes() for n in order)
        text = by_step[step]["samples"][prompt]
        checkpoints.append(
            {
                "step": step,
                "train": curve[step]["train"],
                "val": curve[step]["val"],
                "sample_prompt": prompt,
                "sample_text": text[len(prompt) :],
                "w": base64.b64encode(block).decode("ascii"),
            }
        )
        model = TinyGPT(config, dtype=np.float32)
        model.load_state({n: weights[n].astype(np.float32) for n in order})
        ids = np.array([vocab.index(c) for c in CHECK_PROMPT], dtype=np.int64)[None, :]
        logits = model.forward(ids, keep_attention=True)[0, -1].astype(np.float64)
        vectors.append(
            {
                "step": step,
                "logits": [round(float(v), 5) for v in logits],
                "attention_last_layer_head0": [
                    round(float(v), 5) for v in model.last_attention[-1][0, 0, -1]
                ],
            }
        )

    mem = report["memorisation"]["temperature_0.8"]
    ref = report["memorisation"]["reference_real_unseen_articles"]
    loss = report["loss_nats_per_char"]
    honest = (
        f"How good is it, honestly? On the one article it never saw it scores {loss['test']:.2f} "
        f"(lower is better; random guessing is {loss['uniform_guess']:.2f}, a letter-pair model "
        f"{report['baselines_nats_per_char']['letter_pair']['test']:.2f}, a three-letter model "
        f"{report['baselines_nats_per_char']['letter_triple']['test']:.2f}). Copying: in "
        f"{mem['samples']} samples, the longest stretch repeated word for word from the training "
        f"articles was {mem['longest_copied_run_max']} letters, and "
        f"{mem['share_of_24_char_windows_in_training_text'] * 100:.1f}% of 24-letter windows "
        f"appeared in the training text (real unseen articles: "
        f"{ref['share_of_24_char_windows_in_training_text'] * 100:.1f}%)."
    )
    data = {
        "config": config.to_dict(),
        "vocab": vocab,
        "params": report["parameters"],
        "chars": report["chars"]["train"],
        "seconds": report["training"]["seconds"],
        "uniform": loss["uniform_guess"],
        "pair": report["baselines_nats_per_char"]["letter_pair"]["val"],
        "valLoss": loss["validation"],
        "chosen": report["training"]["checkpoint_chosen_on_validation"],
        "honest": honest,
        "curve": [{k: c[k] for k in ("step", "train", "val")} for c in report["curve"]],
        "checkpoints": checkpoints,
        "promptLength": 0,
    }
    # The chart compares against validation text, so quote the validation baseline there and
    # the test numbers only in the sentence that says they are test numbers.
    template = (HERE / "template.html").read_text(encoding="utf-8")
    page = template.replace("/*__ENGINE__*/", (HERE / "engine.js").read_text(encoding="utf-8"))
    page = page.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    args.out.write_text(page, encoding="utf-8")
    (HERE / "check-vectors.json").write_text(
        json.dumps(
            {"prompt": CHECK_PROMPT, "vectors": vectors, "config": config.to_dict(), "vocab": vocab}
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

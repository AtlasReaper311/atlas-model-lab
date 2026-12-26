#!/usr/bin/env python3
"""Score the network on a folder of one-shot sounds made by another maker.

The folder comes from ``scripts/hearing/motion-oneshots.mjs`` (Atlas Motion's synth) and holds
``labels.json`` plus one WAV per sound. Each sound is a single hit, or a pitched note that
is not a drum, 0.14 s in.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_model_lab.hearing import DRUMS, HearingNet
from atlas_model_lab.hearing.data import load_audio, onset_patch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/hearing-mlp.npz"))
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    net = HearingNet.load(args.model)
    labels = json.loads((args.folder / "labels.json").read_text())
    table: dict[str, dict[str, int]] = {}
    for item in labels:
        picture = onset_patch(load_audio(args.folder / item["file"]))
        if picture is None:
            heard = "no onset found"
        else:
            row = net.probabilities(picture[None, :])[0]
            heard = "+".join(d for d, p in zip(DRUMS, row, strict=True) if p >= 0.5) or "nothing"
        table.setdefault(item["source"], {})
        table[item["source"]][heard] = table[item["source"]].get(heard, 0) + 1

    summary: dict[str, object] = {"what_was_heard": table}
    print(f"{'sound':7} what the network said")
    for source, row in table.items():
        total = sum(row.values())
        print(
            f"{source:7} "
            + ", ".join(f"{k}: {v}" for k, v in sorted(row.items(), key=lambda x: -x[1]))
        )
        if source in DRUMS:
            summary[f"{source}_right"] = round(row.get(source, 0) / total, 4)
    drums_exact = sum(table[d].get(d, 0) for d in DRUMS if d in table)
    drums_total = sum(sum(table[d].values()) for d in DRUMS if d in table)
    others = [s for s in table if s not in DRUMS]
    quiet = sum(table[s].get("nothing", 0) + table[s].get("no onset found", 0) for s in others)
    others_total = sum(sum(table[s].values()) for s in others)
    print(
        f"\ndrums named exactly: {drums_exact}/{drums_total}; "
        f"notes left alone: {quiet}/{others_total}"
    )
    summary["drums_exact"] = [drums_exact, drums_total]
    summary["notes_left_alone"] = [quiet, others_total]
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

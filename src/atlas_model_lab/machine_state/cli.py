"""Command line: record, import-state, train, evaluate, check. Nothing here is scheduled."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from atlas_model_lab.machine_state import evaluate as ev
from atlas_model_lab.machine_state.check import run_check
from atlas_model_lab.machine_state.detectors import NeuralNormality
from atlas_model_lab.machine_state.features import window_features
from atlas_model_lab.machine_state.recorder import (
    DEFAULT_URL,
    append_sample,
    inside_git_work_tree,
    record,
)
from atlas_model_lab.machine_state.samples import STATES


def _private(path: Path) -> Path:
    if inside_git_work_tree(path):
        raise SystemExit(f"{path} is inside a git work tree; use a private folder outside it")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atlas_model_lab.machine_state")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="record readings for a fixed time (hand run)")
    rec.add_argument("--out", type=Path, required=True)
    rec.add_argument("--minutes", type=float, required=True)
    rec.add_argument("--url", default=DEFAULT_URL)
    rec.add_argument("--no-gpu-extras", action="store_true")
    rec.add_argument("--days", type=float, help="stop by itself this long after the first start")
    rec.add_argument("--stop-file", type=Path, help="stop, and refuse to start, while this exists")
    rec.add_argument("--mark-own-work", action="store_true")

    imp = sub.add_parser(
        "import-state", help="turn the sampler's saved detector state into a recording"
    )
    imp.add_argument("--state-file", type=Path, required=True)
    imp.add_argument("--out", type=Path, required=True)

    for name in ("train", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data", type=Path, required=True, help="folder of samples-*.jsonl")
        cmd.add_argument("--seed", type=int, default=0)
        if name == "train":
            cmd.add_argument("--model", type=Path, required=True)
        else:
            cmd.add_argument("--json", type=Path)

    chk = sub.add_parser("check", help="write a verdict file from the newest readings")
    chk.add_argument("--data", type=Path, required=True)
    chk.add_argument("--model", type=Path, required=True)
    chk.add_argument("--verdict", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "record":
        folder = _private(args.out)
        until = None
        if args.days:
            folder.mkdir(parents=True, exist_ok=True)
            until_file = folder / "until.txt"
            if not until_file.exists():
                until_file.write_text(str(time.time() + args.days * 86400.0), encoding="utf-8")
            until = float(until_file.read_text(encoding="utf-8"))
            if time.time() >= until:
                print("recording period is over; nothing to do")
                return 0
        if args.stop_file and args.stop_file.exists():
            print("stop file present; not recording")
            return 0
        saved = record(
            folder,
            stop_file=args.stop_file,
            until_ts=until,
            mark_own_work=args.mark_own_work,
            minutes=args.minutes,
            url=args.url,
            gpu_extras=not args.no_gpu_extras,
        )
        print(f"saved {saved} readings")
    elif args.command == "import-state":
        folder = _private(args.out)
        folder.mkdir(parents=True, exist_ok=True)

        samples = ev.load_sampler_state(args.state_file)
        for sample in samples:
            append_sample(folder, sample)
        print(f"imported {len(samples)} readings")
    elif args.command in {"train", "evaluate"}:
        samples = ev.load_jsonl(sorted(_private(args.data).glob("samples-*.jsonl")))
        if args.command == "train":
            windows = window_features(samples)
            model = NeuralNormality(seed=args.seed)
            model.fit(windows, [s for s in STATES if s in windows.states])
            model.save(args.model)
            print(f"trained {sorted(model.nets)}; minutes seen {model.train_minutes}")
        else:
            report = ev.evaluate(samples, seed=args.seed)
            print(ev.render_markdown(report))
            if args.json:
                args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")
    else:
        verdict = run_check(args.data, args.model, args.verdict, time.time())
        print(json.dumps({k: verdict[k] for k in ("status", "why") if k in verdict}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

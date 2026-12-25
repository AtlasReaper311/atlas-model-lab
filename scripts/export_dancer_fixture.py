#!/usr/bin/env python3
"""Write a small fixture so the JavaScript engine can be checked against the NumPy one."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atlas_model_lab.dance import brain
from atlas_model_lab.dance.sim import rollout
from atlas_model_lab.dance.tracks import corrupt, make_track


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("web/dancer/test/fixture.json"))
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()

    data = np.load(args.snapshots)
    vector = data[sorted(data.files)[-1]]
    truth = make_track("breakbeat", 112.0, args.seconds, lead_in=1.5)
    heard = corrupt(truth, np.random.default_rng(3))
    record = rollout(vector[None, :], [truth], ear_tracks=[heard], keep_frames=True)
    assert record.frames is not None
    frames = record.frames[::2, 0]
    fixture = {
        "sizes": list(brain.SIZES),
        "vector": [float(v) for v in vector],
        "duration": args.seconds,
        "hits": {k: [float(t) for t in v] for k, v in heard.hits.items()},
        "frames": np.round(frames, 6).tolist(),
        "strikes": [round(float(i) * record.dt, 3) for i in np.nonzero(record.strikes[:, 0])[0]],
    }
    args.out.write_text(json.dumps(fixture), encoding="utf-8")
    print(f"wrote {args.out}: {len(frames)} frames, {len(fixture['strikes'])} strikes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build the single-file preview page for the dancing creature from trained snapshots."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atlas_model_lab.dance import brain, physics
from atlas_model_lab.dance.report import (
    evaluate_group,
    fresh_tracks,
    random_baseline,
    summarise,
)
from atlas_model_lab.dance.score import Score, score_record
from atlas_model_lab.dance.sim import rollout
from atlas_model_lab.dance.tracks import Track, make_track, standin_track

DEMO_SECONDS = 16.0
HOW = (
    "How it learns: each generation tries 96 slightly mutated copies of the brain on fresh "
    "random songs, scores each on stomping the kick, nodding on the snare, flicking its tail on "
    "the hat, staying upright and varying its moves, then nudges the brain toward the copies "
    "that did better. The brain is the lab's own Dense and ReLU layers. Nobody scripts a move."
)


def load_snapshots(path: Path) -> tuple[list[int], np.ndarray]:
    data = np.load(path)
    names = sorted(data.files)
    return [int(n.split("_")[1]) for n in names], np.stack([data[n] for n in names])


def load_window(hits: dict[str, list[float]]) -> Track:
    """Cut seconds 2 to 18 of the film song, so its first kick lands at 2 s like the others."""

    cut = {
        k: np.array(sorted(t - 2.0 for t in v if 2.0 <= t < 2.0 + DEMO_SECONDS), dtype=np.float64)
        for k, v in hits.items()
    }
    return Track("film hits", 120.0, DEMO_SECONDS, cut)


def encode(frames: np.ndarray) -> str:
    """Frames (steps, points, 2) in metres to little-endian int16 millimetres, base64."""

    sub = np.clip(np.round(frames[::2] * 1000.0), -32000, 32000).astype("<i2")
    return base64.b64encode(sub.tobytes()).decode("ascii")


def stats_of(score: Score) -> dict[str, float]:
    return {
        "kick": round(score.kick, 4),
        "hit": round(score.kick_hit_rate, 4),
        "err": round(score.kick_error_ms, 1),
        "stray": round(score.stray_stomps_per_bar, 2),
        "alive": round(score.alive, 3),
    }


def strike_times(record_strikes: np.ndarray, column: int, dt: float) -> list[float]:
    return [round(float(i) * dt, 3) for i in np.nonzero(record_strikes[:, column])[0]]


def pct(value: float) -> str:
    return f"{value * 100:.0f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ears", type=Path, required=True, help="folder with snapshots.npz")
    parser.add_argument("--deaf", type=Path, required=True, help="folder with snapshots.npz")
    parser.add_argument("--heard", help="hit list JSON from the hearing network")
    parser.add_argument("--truth", help="true hit times JSON logged by the film generator")
    parser.add_argument("--template", type=Path, default=Path("web/dancer/template.html"))
    parser.add_argument("--out", type=Path, default=Path("web/dancer/index.html"))
    parser.add_argument("--results", type=Path, default=Path("docs/dancer-results.json"))
    args = parser.parse_args()

    gens, vectors = load_snapshots(args.ears / "snapshots.npz")
    deaf_gens, deaf_vectors = load_snapshots(args.deaf / "snapshots.npz")
    final_deaf = deaf_vectors[-1:]

    film = standin_track(duration=DEMO_SECONDS)
    never = make_track("shuffle", 117.0, DEMO_SECONDS, lead_in=2.0, name="shuffle 117 bpm")
    demo: list[tuple[str, str, Track, str]] = [
        ("film", "The film song, 120 BPM", film, "familiar style"),
        ("new", "A song it never heard", never, "new style"),
    ]
    # The film song as the hearing network heard it, scored against the true times.
    heard_path = Path(args.heard) if args.heard else None
    scoring: dict[int, Track] = {}
    if heard_path and args.truth:
        heard = load_window(json.loads(heard_path.read_text())["hits"])
        truth_raw = json.loads(Path(args.truth).read_text())["hits"]
        truth = load_window(
            {k: [e["t"] for e in truth_raw if e["drum"] == k] for k in ("kick", "snare", "hat")}
        )
        demo.append(("heard", "The film song, as the network heard it", heard, "familiar style"))
        scoring[len(demo) - 1] = truth
    tracks = [d[2] for d in demo]

    # Recorded runs for the page.
    runs: dict[str, dict[str, list[dict[str, object]]]] = {"ears": {}, "deaf": {}}
    record = rollout(vectors, tracks, keep_frames=True)
    scores = score_record(record, tracks, len(gens))
    for j, truth_track in scoring.items():
        against_truth = score_record(record, [truth_track] * len(tracks), len(gens))
        for i in range(len(gens)):
            scores[i * len(tracks) + j] = against_truth[i * len(tracks) + j]
    assert record.frames is not None
    for j, (tid, _, _, _) in enumerate(demo):
        runs["ears"][tid] = []
        for i in range(len(gens)):
            column = i * len(tracks) + j
            runs["ears"][tid].append(
                {
                    "frames": encode(record.frames[:, column]),
                    "strikes": strike_times(record.strikes, column, record.dt),
                    "stats": stats_of(scores[column]),
                }
            )
    record_d = rollout(final_deaf, tracks, deaf=True, keep_frames=True)
    scores_d = score_record(record_d, tracks, 1)
    for j, truth_track in scoring.items():
        scores_d[j] = score_record(record_d, [truth_track] * len(tracks), 1)[j]
    assert record_d.frames is not None
    for j, (tid, _, _, _) in enumerate(demo):
        runs["deaf"][tid] = [
            {
                "frames": encode(record_d.frames[:, j]),
                "strikes": strike_times(record_d.strikes, j, record_d.dt),
                "stats": stats_of(scores_d[j]),
            }
        ]

    # Honest numbers on fresh tracks.
    fresh = fresh_tracks()
    curve: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    results: dict[str, object] = {"generations": gens}
    for tid, _, _, group in demo:
        tset = fresh[group]
        per_gen = [
            summarise(evaluate_group(vectors[i : i + 1], tset, deaf=False))
            for i in range(len(gens))
        ]
        deaf_sum = summarise(evaluate_group(final_deaf, tset, deaf=True))
        random_sum = random_baseline(40, tset)
        curve[tid] = {
            "ears": [round(p["kick"], 4) for p in per_gen],
            "deaf": round(deaf_sum["kick"], 4),
            "random": round(random_sum["kick"], 4),
            "curveLabel": group,
        }
        final = per_gen[-1]
        results[group] = {
            "random_brains": random_sum,
            "ears_off_final": deaf_sum,
            "hearing_final": final,
            "hearing_by_generation": per_gen,
        }
        for label, s, good in (
            (f"Untrained brains, {group}", random_sum, False),
            (f"Ears off, {group}", deaf_sum, False),
            (f"Hearing creature, {group}", final, True),
        ):
            rows.append(
                {
                    "label": label,
                    "score": round(s["kick"] * 100),
                    "hit": pct(s["kick_hit_rate"]) + "%",
                    "err": f"{s['kick_error_ms']:.0f}",
                    "stray": f"{s['stray_stomps_per_bar']:.1f}",
                    "alive": pct(s["alive"]) + "%",
                    "good": good,
                }
            )
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=1), encoding="utf-8")

    fam = results["familiar style"]
    new = results["new style"]
    assert isinstance(fam, dict) and isinstance(new, dict)
    text = (
        "<b>How these numbers were made.</b> Twelve songs per row that no run ever trained or "
        'was checked on. "Familiar style" uses the drum patterns it practised at tempos it '
        'never met. "New style" is a swung shuffle, which was never in training at all. '
        "Timing score is how well its stomps match the kicks and how few extra stomps it makes "
        "(100 would be perfect). Kicks stomped on its own would be easy to cheat by stomping "
        "constantly, which is why extra stomps are counted too."
    )
    data = {
        "version": 1,
        "fps": 30,
        "facts": (
            f"NumPy only · {brain.parameter_count():,} numbers to learn · "
            f"evolution, no backpropagation · {gens[-1]} generations"
        ),
        "how": HOW,
        "tracks": [
            {
                "id": tid,
                "label": label,
                "bpm": tr.bpm,
                "duration": tr.duration,
                "hits": {k: [round(float(t), 3) for t in v] for k, v in tr.hits.items()},
                "curveLabel": group,
            }
            for tid, label, tr, group in demo
        ],
        "gens": gens,
        "runs": runs,
        "curve": curve,
        "summary": {"rows": rows, "text": text},
    }
    html = args.template.read_text(encoding="utf-8").replace(
        "/*__DATA__*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    )
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out} ({len(html) / 1024:.0f} KB)")
    for name, group in (("familiar", fam), ("new", new)):
        print(
            f"{name}: random {group['random_brains']['kick']:.2f} "
            f"deaf {group['ears_off_final']['kick']:.2f} "
            f"hearing {group['hearing_final']['kick']:.2f}"
        )
    _ = (deaf_gens, physics.POINTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

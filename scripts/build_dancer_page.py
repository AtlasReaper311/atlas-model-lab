#!/usr/bin/env python3
"""Build the single-file preview page: creature brains, hearing network and both engines."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atlas_model_lab.dance import brain
from atlas_model_lab.dance.report import (
    as_heard,
    evaluate_group,
    fresh_tracks,
    random_baseline,
    summarise,
)
from atlas_model_lab.dance.score import Score
from atlas_model_lab.dance.tracks import Track, make_track, standin_track

DEMO_SECONDS = 16.0
HOW = (
    "How it learns: each generation tries 112 slightly mutated copies of the brain on fresh "
    "random songs, some of them heard through a listener that misses and invents hits. It "
    "scores each on stomping the kick, nodding on the snare, flicking its tail on the hat, "
    "bouncing on the beat, staying upright and varying its moves, then nudges the brain toward "
    "the copies that did better. The brain is the lab's own Dense and ReLU layers. Nobody "
    "scripts a move."
)
EXPLAIN = (
    "<b>How these numbers were made.</b> Twelve songs per style that no run ever trained on "
    'or was checked on. "Familiar style" uses drum patterns it practised, at tempos it never '
    'met. "New style" is a swung shuffle, which was never in training. "As heard" means the '
    "creature was given a hit list with the kinds of mistakes the hearing network makes: "
    "missed hats, a few missed snares, wobbly timing, a few invented hits. The score is always "
    "judged against the exact times. Timing score is how well its stomps match the kicks and "
    "how few extra stomps it makes (100 is perfect). Hit rate alone would be easy to cheat by "
    "stomping constantly, which is why extra stomps are counted too."
)


def b64(array: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(array.astype(dtype)).tobytes()).decode("ascii")


def load_snapshots(path: Path) -> tuple[list[int], np.ndarray]:
    data = np.load(path)
    names = sorted(data.files)
    return [int(n.split("_")[1]) for n in names], np.stack([data[n] for n in names])


def hearing_block(path: Path) -> str:
    """Weights in the order the browser engine reads: w0, b0, w1, b1, w2, b2 as float32."""

    data = np.load(path)
    parts = []
    for layer in range(3):
        parts.append(data[f"weights_{layer}"].astype("<f4").reshape(-1))
        parts.append(data[f"bias_{layer}"].astype("<f4").reshape(-1))
    return base64.b64encode(np.concatenate(parts).tobytes()).decode("ascii")


def window(hits: dict[str, list[float]], name: str) -> Track:
    """Seconds 2 to 18 of a long song, moved so the drums start at 2 s."""

    cut = {
        k: np.array(sorted(t - 2.0 for t in v if 2.0 <= t < 2.0 + DEMO_SECONDS), dtype=np.float64)
        for k, v in hits.items()
    }
    return Track(name, 120.0, DEMO_SECONDS, cut)


def stats_of(score: Score) -> dict[str, float]:
    return {
        "kick": round(score.kick, 4),
        "hit": round(score.kick_hit_rate, 4),
        "err": round(score.kick_error_ms, 1),
        "stray": round(score.stray_stomps_per_bar, 2),
        "alive": round(score.alive, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ears", type=Path, required=True, help="folder with snapshots.npz")
    parser.add_argument("--deaf", type=Path, required=True, help="folder with snapshots.npz")
    parser.add_argument("--hearing-model", type=Path, required=True, help="hearing-mlp.npz")
    parser.add_argument("--heard", type=Path, help="hit list from the hearing network")
    parser.add_argument("--truth", type=Path, help="exact hit times logged by the generator")
    parser.add_argument("--template", type=Path, default=Path("web/dancer/template.html"))
    parser.add_argument("--out", type=Path, default=Path("web/dancer/index.html"))
    parser.add_argument("--results", type=Path, default=Path("docs/dancer-results.json"))
    args = parser.parse_args()

    gens, vectors = load_snapshots(args.ears / "snapshots.npz")
    _, deaf_vectors = load_snapshots(args.deaf / "snapshots.npz")
    final_deaf = deaf_vectors[-1:]

    # Demo songs: (id, label, exact track, track given to the ears, style group)
    demo: list[tuple[str, str, Track, Track, str]] = []
    film = standin_track(duration=DEMO_SECONDS)
    if args.heard and args.truth:
        truth_raw = json.loads(args.truth.read_text())["hits"]
        film = window(
            {k: [e["t"] for e in truth_raw if e["drum"] == k] for k in ("kick", "snare", "hat")},
            "film",
        )
        heard = window(json.loads(args.heard.read_text())["hits"], "film heard")
        demo.append(("film", "The film song, 120 BPM", film, film, "familiar style"))
        demo.append(
            ("heard", "The film song, as the network heard it", film, heard, "familiar style")
        )
    else:
        demo.append(("film", "The film song, 120 BPM", film, film, "familiar style"))
    never = make_track("shuffle", 117.0, DEMO_SECONDS, lead_in=2.0, name="shuffle 117 bpm")
    demo.append(("new", "A song it never heard", never, never, "new style"))

    truth_tracks = [d[2] for d in demo]
    ear_tracks = [d[3] for d in demo]
    stats: dict[str, list[dict[str, float]]] = {d[0]: [] for d in demo}
    for i in range(len(gens)):
        scores = evaluate_group(vectors[i : i + 1], truth_tracks, False, ear_tracks)
        for d, s in zip(demo, scores, strict=True):
            stats[d[0]].append(stats_of(s))
    deaf_scores = evaluate_group(final_deaf, truth_tracks, True, ear_tracks)
    deaf_stats = {d[0]: stats_of(s) for d, s in zip(demo, deaf_scores, strict=True)}

    fresh = fresh_tracks()
    curve: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    results: dict[str, object] = {"generations": gens}
    for group, tset in fresh.items():
        heard_set = as_heard(tset)
        per_gen = [
            summarise(evaluate_group(vectors[i : i + 1], tset, False)) for i in range(len(gens))
        ]
        final_exact = per_gen[-1]
        final_heard = summarise(evaluate_group(vectors[-1:], tset, False, heard_set))
        deaf_sum = summarise(evaluate_group(final_deaf, tset, True))
        random_sum = random_baseline(40, tset)
        curve[group] = {
            "ears": [round(p["kick"], 4) for p in per_gen],
            "deaf": round(deaf_sum["kick"], 4),
            "random": round(random_sum["kick"], 4),
        }
        results[group] = {
            "random_brains": random_sum,
            "ears_off_final": deaf_sum,
            "hearing_final_exact_ears": final_exact,
            "hearing_final_heard_ears": final_heard,
            "hearing_by_generation": per_gen,
        }
        for label, s, good in (
            (f"Untrained brains, {group}", random_sum, False),
            (f"Ears off, {group}", deaf_sum, False),
            (f"Hearing creature, exact times, {group}", final_exact, True),
            (f"Hearing creature, as heard, {group}", final_heard, True),
        ):
            rows.append(
                {
                    "label": label,
                    "score": round(s["kick"] * 100),
                    "hit": f"{s['kick_hit_rate'] * 100:.0f}%",
                    "err": f"{s['kick_error_ms']:.0f}",
                    "stray": f"{s['stray_stomps_per_bar']:.1f}",
                    "alive": f"{s['alive'] * 100:.0f}%",
                    "good": good,
                }
            )
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=1), encoding="utf-8")

    data = {
        "version": 2,
        "facts": (
            f"NumPy only · {brain.parameter_count():,} numbers in its brain · "
            f"evolution, no backpropagation · {gens[-1]} generations"
        ),
        "how": HOW,
        "sizes": list(brain.SIZES),
        "songs": [
            {
                "id": d[0],
                "label": d[1],
                "duration": d[3].duration,
                "bpm": d[3].bpm,
                "group": d[4],
                "hits": {k: [round(float(t), 3) for t in v] for k, v in d[3].hits.items()},
            }
            for d in demo
        ],
        "gens": gens,
        "brains": [b64(v, "<f8") for v in vectors],
        "deafBrain": b64(final_deaf[0], "<f8"),
        "stats": stats,
        "deafStats": deaf_stats,
        "curve": curve,
        "hearing": "",
        "summary": {"rows": rows, "text": EXPLAIN},
    }
    data["hearing"] = hearing_block(args.hearing_model)
    here = args.template.parent
    html = (
        args.template.read_text(encoding="utf-8")
        .replace("/*__HEARING_ENGINE__*/", (here / "hearing-engine.js").read_text(encoding="utf-8"))
        .replace("/*__DANCER_ENGINE__*/", (here / "engine.js").read_text(encoding="utf-8"))
        .replace("/*__DATA__*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    )
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out} ({len(html) / 1024:.0f} KB)")
    for group in fresh:
        g = results[group]
        assert isinstance(g, dict)
        print(
            f"{group}: random {g['random_brains']['kick']:.2f} "
            f"deaf {g['ears_off_final']['kick']:.2f} "
            f"exact {g['hearing_final_exact_ears']['kick']:.2f} "
            f"heard {g['hearing_final_heard_ears']['kick']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

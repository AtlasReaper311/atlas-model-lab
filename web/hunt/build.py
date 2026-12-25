"""Build the self-contained hunters-and-hiders page from a trained run.

Usage:
    python web/hunt/build.py models/hunt/seed-2026 [--check]

Reads snapshots.npz and evaluation.json from the run folder, writes web/hunt/dist/index.html with
the weights embedded (one HTML file, no network use). With --check it also writes
web/hunt/dist/fixture.json: games recorded from the Python simulation, which
web/hunt/test/engine.test.cjs replays through the JavaScript engine.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
sys.path.insert(0, str(HERE / "test"))

from atlas_model_lab.hunt import brain  # noqa: E402
from atlas_model_lab.hunt.report import load_snapshots  # noqa: E402


def pct(x: float) -> str:
    return f"{round(x * 100)}%"


def describe(ev: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    """Plain-language findings and a results table, written from the measured numbers only."""

    last = len(ev["generations"]) - 1
    cs, sv = ev["cross_caught"], ev["cross_survival"]
    table: list[list[Any]] = [
        ["Gen 0 hunters v gen 0 hiders (both clueless)", sv[0][0], cs[0][0]],
        ["Final hunters v gen 0 hiders", sv[last][0], cs[last][0]],
        ["Gen 0 hunters v final hiders", sv[0][last], cs[0][last]],
        ["Final hunters v final hiders", sv[last][last], cs[last][last]],
        [
            "Gen 0 hunters v hand-written runner",
            ev["hunters_vs_runner"][0]["survival"],
            ev["hunters_vs_runner"][0]["caught"],
        ],
        [
            "Final hunters v hand-written runner",
            ev["hunters_vs_runner"][last]["survival"],
            ev["hunters_vs_runner"][last]["caught"],
        ],
        [
            "Hand-written chaser v gen 0 hiders",
            ev["hiders_vs_chaser"][0]["survival"],
            ev["hiders_vs_chaser"][0]["caught"],
        ],
        [
            "Hand-written chaser v final hiders",
            ev["hiders_vs_chaser"][last]["survival"],
            ev["hiders_vs_chaser"][last]["caught"],
        ],
        [
            "Hand-written chaser v hand-written runner",
            ev["scripted"]["chaser_vs_runner"]["survival"],
            ev["scripted"]["chaser_vs_runner"]["caught"],
        ],
        [
            "Hand-written chaser v hiders standing still",
            ev["scripted"]["chaser_vs_frozen"]["survival"],
            ev["scripted"]["chaser_vs_frozen"]["caught"],
        ],
    ]
    notes = (
        json.loads((HERE / "notes.json").read_text("utf-8"))
        if (HERE / "notes.json").exists()
        else []
    )
    return notes, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    gens, hunters, hiders = load_snapshots(args.run / "snapshots.npz")
    ev = json.loads((args.run / "evaluation.json").read_text("utf-8"))
    assert ev["generations"] == gens
    notes, table = describe(ev)
    levels = [
        {
            "gen": g,
            "hunters": base64.b64encode(hunters[i].astype("<f4").tobytes()).decode("ascii"),
            "hiders": base64.b64encode(hiders[i].astype("<f4").tobytes()).decode("ascii"),
        }
        for i, g in enumerate(gens)
    ]
    data = {"levels": levels, "eval": ev, "notes": notes, "table": table}
    template = (HERE / "index.template.html").read_text("utf-8")
    page = (
        template.replace("/*__ENGINE__*/", (HERE / "engine.js").read_text("utf-8"))
        .replace("__DATA__", json.dumps(data, separators=(",", ":")))
        .replace("__PARAMS__", str(brain.PARAMS))
    )
    DIST.mkdir(exist_ok=True)
    (DIST / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {DIST / 'index.html'} ({len(page) / 1024:.0f} KB)")

    if args.check:
        from make_fixture import make  # type: ignore[import-not-found]

        expected = ev["cross_survival"][-1][-1]
        make(DIST / "fixture.json", hunters[-1], hiders[-1], expected)
        print("wrote fixture.json from the final brains")


if __name__ == "__main__":
    main()

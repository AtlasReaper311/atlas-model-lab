"""Score a list of heard hits against the true list, hit by hit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atlas_model_lab.hearing.listen import Hit
from atlas_model_lab.hearing.synth import DRUMS


@dataclass(frozen=True, slots=True)
class DrumScore:
    drum: str
    true_hits: int
    heard: int
    matched: int
    median_error_ms: float

    @property
    def precision(self) -> float:
        return self.matched / self.heard if self.heard else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.true_hits if self.true_hits else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0


def score_hits(
    heard: list[Hit], truth: list[tuple[float, str]], *, tolerance: float = 0.04
) -> list[DrumScore]:
    """Match each heard hit to at most one true hit of the same drum within ``tolerance`` s."""

    scores: list[DrumScore] = []
    for drum in DRUMS:
        wanted = sorted(t for t, name in truth if name == drum)
        got = sorted(hit.time for hit in heard if hit.drum == drum)
        used = [False] * len(wanted)
        errors: list[float] = []
        for time in got:
            best, best_gap = -1, tolerance + 1.0
            for index, target in enumerate(wanted):
                gap = abs(time - target)
                if not used[index] and gap <= tolerance and gap < best_gap:
                    best, best_gap = index, gap
            if best >= 0:
                used[best] = True
                errors.append((time - wanted[best]) * 1000.0)
        scores.append(
            DrumScore(
                drum,
                len(wanted),
                len(got),
                len(errors),
                float(np.median(np.abs(errors))) if errors else 0.0,
            )
        )
    return scores


def confusions(
    heard: list[Hit], truth: list[tuple[float, str]], *, tolerance: float = 0.04
) -> dict[str, dict[str, int]]:
    """For each true drum, count what was heard near it: another drum, or nothing."""

    table: dict[str, dict[str, int]] = {drum: {} for drum in DRUMS}
    for time, drum in truth:
        near = sorted({h.drum for h in heard if abs(h.time - time) <= tolerance})
        key = "+".join(near) if near else "nothing"
        table[drum][key] = table[drum].get(key, 0) + 1
    return table


def load_truth(path: Path) -> list[tuple[float, str]]:
    """Read true hits from either JSON shape: a flat list of {t, drum} or {drum: [times]}."""

    hits = json.loads(path.read_text())["hits"]
    if isinstance(hits, dict):
        return [(float(t), str(drum)) for drum, times in hits.items() for t in times]
    return [(float(h["t"]), str(h["drum"])) for h in hits]

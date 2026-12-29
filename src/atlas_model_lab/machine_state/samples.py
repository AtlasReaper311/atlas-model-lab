"""Machine samples: the numbers the engine reads, and the state each one belongs to.

Only machine numbers live here. There is deliberately no field for a process name, a window
title, a file name or anything from a conversation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

METRICS: tuple[str, ...] = ("cpu_pct", "ram_pct", "gpu_util_pct", "gpu_temp_c", "vram_mb")

# Smallest change that counts as movement for each metric. They stop a metric that barely moves
# in normal use (RAM percent, or a pinned VRAM figure) from turning tiny noise into huge scores.
FLOORS: dict[str, float] = {
    "cpu_pct": 1.5,
    "ram_pct": 0.4,
    "gpu_util_pct": 2.0,
    "gpu_temp_c": 1.5,
    "vram_mb": 80.0,
}

STATES: tuple[str, ...] = ("idle", "light_use", "gaming", "ramone_busy")

# gpu_util_pct at or above this with no Ollama model in VRAM is called "gaming". It means any
# heavy GPU job (a game, a render, an encode); the numbers cannot tell those apart.
GAMING_GPU_PCT = 40.0
# gpu_util_pct at or above this with an Ollama model in VRAM is called "ramone_busy".
BUSY_GPU_PCT = 15.0
# A game that is light on GPU use still draws real power: Hitman ran at 27 to 36 percent use and
# 88 to 106 W, where a quiet desktop sits under about 40 W. Power counts as gaming from here.
GAMING_POWER_W = 75.0
# Above either of these (and below gaming) the machine is in light use: a browser, a small game,
# a model loading. It is normal, but it is not the same normal as a quiet idle.
LIGHT_GPU_PCT = 6.0
LIGHT_CPU_PCT = 8.0

SAMPLE_SCHEMA = "atlas-machine-sample/v1"


@dataclass(frozen=True, slots=True)
class Sample:
    """One reading of the machine at one moment."""

    ts: float
    cpu_pct: float
    ram_pct: float
    gpu_util_pct: float
    gpu_temp_c: float
    vram_mb: float
    ollama_vram_mb: float = 0.0
    gpu_power_w: float | None = None
    gpu_fan_pct: float | None = None
    gpu_clock_mhz: float | None = None
    # True while our own heavy work (a render, a training run) was running. Such readings are
    # kept but never learned as normal.
    excluded: bool = False
    # True while Ramone's model server says it is working on a request. None when not known.
    llm_busy: bool | None = None

    def values(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in METRICS)

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"schema": SAMPLE_SCHEMA, "ts": round(self.ts, 3)}
        for name in METRICS:
            record[name] = getattr(self, name)
        record["ollama_vram_mb"] = self.ollama_vram_mb
        for extra in ("gpu_power_w", "gpu_fan_pct", "gpu_clock_mhz"):
            value = getattr(self, extra)
            if value is not None:
                record[extra] = value
        if self.excluded:
            record["excluded"] = True
        if self.llm_busy is not None:
            record["llm_busy"] = self.llm_busy
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Sample | None:
        """Parse one stored record, or return None when a core metric is missing or invalid."""

        try:
            core = {name: float(record[name]) for name in METRICS}
            ts = float(record["ts"])
        except (KeyError, TypeError, ValueError):
            return None
        if not all(_finite(v) for v in (*core.values(), ts)):
            return None
        extras: dict[str, float | None] = {}
        for extra in ("gpu_power_w", "gpu_fan_pct", "gpu_clock_mhz"):
            raw = record.get(extra)
            extras[extra] = float(raw) if isinstance(raw, int | float) and _finite(raw) else None
        raw_ollama = record.get("ollama_vram_mb", 0.0)
        ollama = float(raw_ollama) if isinstance(raw_ollama, int | float) else 0.0
        return cls(
            ts=ts,
            ollama_vram_mb=ollama if _finite(ollama) else 0.0,
            excluded=record.get("excluded") is True,
            llm_busy=record["llm_busy"] if isinstance(record.get("llm_busy"), bool) else None,
            **core,
            **extras,
        )


def _finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def parse_iso(value: str) -> float | None:
    """Parse an ISO 8601 UTC time such as ``2026-12-25T18:00:03.096369Z`` to epoch seconds."""

    try:
        text = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def from_sampler_payload(
    payload: Mapping[str, Any], extras: Mapping[str, float | None] | None = None
) -> Sample | None:
    """Turn one ``/telemetry`` document from specular-telemetry into a Sample.

    Returns None when the GPU block is missing or any core number is absent, rather than
    inventing zeros. Model names are dropped; only the VRAM that loaded models hold is kept.
    """

    try:
        gpu = payload["gpu"]
        ts = parse_iso(str(payload["sampled_at"]))
        record: dict[str, Any] = {
            "ts": ts,
            "cpu_pct": payload["cpu"]["overall_pct"],
            "ram_pct": payload["ram"]["pct"],
            "gpu_util_pct": gpu["utilisation_pct"],
            "gpu_temp_c": gpu["temperature_c"],
            "vram_mb": gpu["vram_used_mb"],
        }
    except (KeyError, TypeError):
        return None
    loaded = payload.get("ollama", {}).get("loaded", []) if isinstance(payload, Mapping) else []
    ollama = 0.0
    if isinstance(loaded, Sequence):
        for item in loaded:
            if isinstance(item, Mapping) and isinstance(item.get("vram_mb"), int | float):
                ollama += float(item["vram_mb"])
    record["ollama_vram_mb"] = ollama
    if extras:
        record.update({k: v for k, v in extras.items() if v is not None})
    return Sample.from_record(record)


def infer_state(samples: Sequence[Sample]) -> str:
    """Name the state the latest samples are in, from the median of up to the last three.

    ``ramone_busy``: Ramone's model server reports a request in progress, or an Ollama model
    holds VRAM and the GPU is working.
    ``gaming``: the GPU is working hard and no Ollama model is in VRAM.
    ``light_use``: some GPU or CPU work, well short of gaming.
    ``idle``: everything else.
    """

    if not samples:
        raise ValueError("at least one sample is required")
    recent = samples[-3:]
    util = sorted(s.gpu_util_pct for s in recent)[len(recent) // 2]
    ollama = sorted(s.ollama_vram_mb for s in recent)[len(recent) // 2]
    cpu = sorted(s.cpu_pct for s in recent)[len(recent) // 2]
    if all(s.llm_busy for s in recent):
        return "ramone_busy"
    if ollama > 0.0 and util >= BUSY_GPU_PCT:
        return "ramone_busy"
    powers = sorted(s.gpu_power_w for s in recent if s.gpu_power_w is not None)
    power = powers[len(powers) // 2] if powers else 0.0
    if ollama <= 0.0 and (util >= GAMING_GPU_PCT or power >= GAMING_POWER_W):
        return "gaming"
    if util >= LIGHT_GPU_PCT or cpu >= LIGHT_CPU_PCT:
        return "light_use"
    return "idle"


def label_states(samples: Sequence[Sample]) -> list[str]:
    """State for every sample, using the same rule a live check would use."""

    return [infer_state(samples[max(0, i - 2) : i + 1]) for i in range(len(samples))]

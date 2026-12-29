"""Read-only answer to "how is my PC feeling?".

The tool reads ``verdict.json``, which a separate checker writes (see atlas_model_lab
machine_state check). It runs no model, starts no process, opens no network connection and
writes nothing. Standard library only, so it adds no dependency to Ramone's environment.

It is off until a file named ``enabled`` sits next to ``verdict.json``. Deleting that file turns
it off again with no restart.

What it returns is deliberately small and honest:
* a verdict is a prediction from a learned model, never a measurement; the reply says so;
* a verdict older than ten minutes, or one the checker marked unknown, is reported as "can't
  tell right now", never as "fine";
* only numbers and fixed words come back, so nothing from the file can act as an instruction.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

STALE_AFTER_S = 600.0
_STATUSES = {"normal", "odd", "unknown"}
_STATES = {"idle", "gaming", "ramone_busy"}
_METRICS = {"cpu_pct", "ram_pct", "gpu_util_pct", "gpu_temp_c", "vram_mb"}

MACHINE_STATE_SCHEMA = {
    "name": "machine_state",
    "description": (
        "How Atlas's PC (SPECULAR-CORE) is doing right now, from a small learned model of what is "
        "normal for it. Read only. The result is a prediction, not a measurement: say so, and if "
        "it says unknown or stale, say you cannot tell right now instead of saying it is fine."
    ),
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}


def state_dir() -> Path | None:
    """The folder holding ``verdict.json``; set by MACHINE_STATE_DIR, no default on purpose."""

    override = os.environ.get("MACHINE_STATE_DIR")
    return Path(override) if override else None


def machine_state(directory: Path | None = None, now: float | None = None) -> dict[str, Any]:
    folder = directory or state_dir()
    if folder is None or not (folder / "enabled").exists():
        return {"ok": False, "error": "machine state is switched off"}
    stamp = time.time() if now is None else now
    try:
        raw = json.loads((folder / "verdict.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ok": False, "error": "no verdict file; cannot tell right now"}
    if not isinstance(raw, dict) or raw.get("schema") != "atlas-machine-verdict/v1":
        return {"ok": False, "error": "unrecognised verdict file; cannot tell right now"}

    checked = raw.get("checked_at")
    age = stamp - float(checked) if isinstance(checked, int | float) else None
    status = raw.get("status") if raw.get("status") in _STATUSES else "unknown"
    reply: dict[str, Any] = {
        "ok": True,
        "kind": "prediction_not_measurement",
        "status": status,
        "age_seconds": None if age is None else round(age),
    }
    if age is None or age > STALE_AFTER_S or age < -60.0:
        reply["status"] = "unknown"
        reply["note"] = "the last check is too old to trust; cannot tell right now"
        return reply
    if raw.get("state") in _STATES:
        reply["state"] = raw["state"]
    latest = raw.get("latest")
    if isinstance(latest, dict):
        reply["latest"] = {
            k: round(float(v), 1)
            for k, v in latest.items()
            if k in _METRICS and isinstance(v, int | float)
        }
    if status == "odd":
        reply["evidence"] = [
            {
                "metric": e["metric"],
                "value": round(float(e["value"]), 1),
                "typical": round(float(e["typical"]), 1),
            }
            for e in raw.get("evidence", [])[:3]
            if isinstance(e, dict) and e.get("metric") in _METRICS
        ]
    if status == "unknown":
        reply["note"] = "the checker has too little evidence; cannot tell right now"
    return reply


def handle_machine_state(args: dict | None = None, **_kw: Any) -> str:
    return json.dumps(machine_state())

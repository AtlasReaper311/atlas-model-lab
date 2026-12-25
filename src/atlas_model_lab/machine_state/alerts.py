"""One plain line about what is odd, and a limiter so it cannot nag.

Nothing here sends anything. ``build_line`` makes text and ``AlertLimiter`` says whether that
text may go out now. Delivery lives in the integration draft, and it is Discord only: this
package has no text-message path and the limiter has no way to ask for one.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

STATE_WORDS = {
    "idle": "idle",
    "gaming": "under heavy GPU load",
    "ramone_busy": "while Ramone is working",
}

_METRIC_WORDS: dict[str, tuple[str, str, str]] = {
    # metric: (what it is, unit, what usually causes a move)
    "gpu_temp_c": ("GPU temperature", "C", "a background GPU job, or fan or airflow trouble"),
    "cpu_pct": ("CPU use", "%", "a background process such as an update, index or encode"),
    "ram_pct": ("memory use", "%", "something holding more memory than it gives back"),
    "vram_mb": ("GPU memory", "MB", "a model loaded or left loaded"),
    "gpu_util_pct": ("GPU use", "%", "a job using the GPU"),
}


def build_line(verdict: dict[str, Any]) -> str | None:
    """The single Discord line for an ``odd`` verdict, or None for anything else."""

    if verdict.get("status") != "odd":
        return None
    evidence = verdict.get("evidence") or []
    if not evidence:
        return None
    top = evidence[0]
    metric = str(top.get("metric", ""))
    words = _METRIC_WORDS.get(metric)
    if words is None:
        return None
    label, unit, cause = words
    state = STATE_WORDS.get(str(verdict.get("state", "")), "right now")
    value = _format(float(top["value"]), unit)
    typical = _format(float(top["typical"]), unit)
    return f"PC check: {label} is {value}, usually about {typical} {state}. Usually {cause}."


def _format(value: float, unit: str) -> str:
    return f"{value:.0f} {unit}" if unit in {"MB", "C"} else f"{value:.0f}{unit}"


@dataclass
class AlertLimiter:
    """Decide whether a line may be sent. State is a small JSON file; losing it is harmless.

    * the same cause is not repeated until the machine has looked normal for ``clear_after_s``;
    * the same cause waits at least ``cooldown_s`` even then;
    * at most ``daily_cap`` lines per local day, and ``min_gap_s`` between any two;
    * nothing is sent between ``quiet_from`` and ``quiet_until`` local hours.
    """

    path: Path
    cooldown_s: float = 6 * 3600.0
    clear_after_s: float = 1800.0
    daily_cap: int = 2
    min_gap_s: float = 3600.0
    quiet_from: int = 23
    quiet_until: int = 8
    state: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            self.state = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            self.state = {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.state), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def decide(self, verdict: dict[str, Any], now: float, local: datetime) -> tuple[bool, str]:
        """Return ``(send, why)``. Records the send when it says yes."""

        status = verdict.get("status")
        if status == "normal":
            self.state["normal_since"] = self.state.get("normal_since") or now
            self._save()
            return False, "normal"
        if status != "odd":
            return False, "no verdict"
        self.state["normal_since"] = None
        evidence = verdict.get("evidence") or [{}]
        cause = str(evidence[0].get("metric", "unknown"))
        sent: dict[str, float] = self.state.setdefault("sent_at", {})
        day = local.strftime("%Y-%m-%d")
        today = [t for t in self.state.get("sent_log", []) if t.get("day") == day]
        hour = local.hour
        in_quiet = (
            hour >= self.quiet_from or hour < self.quiet_until
            if self.quiet_from > self.quiet_until
            else self.quiet_from <= hour < self.quiet_until
        )
        if in_quiet:
            return False, "quiet hours"
        if len(today) >= self.daily_cap:
            return False, "daily cap reached"
        log = self.state.get("sent_log", [])
        if log and now - float(log[-1]["at"]) < self.min_gap_s:
            return False, "too soon after the last line"
        last = sent.get(cause)
        if last is not None:
            if now - last < self.cooldown_s:
                return False, "same cause still cooling down"
            if self.state.get("open_cause") == cause:
                return False, "same cause, not normal since"
        sent[cause] = now
        self.state["open_cause"] = cause
        self.state["sent_log"] = [*log[-20:], {"at": now, "day": day, "cause": cause}]
        self._save()
        return True, "send"

    def note_recovered(self, now: float) -> None:
        """Call on a normal verdict: a cause counts as closed after ``clear_after_s`` of normal."""

        since = self.state.get("normal_since")
        if since is not None and now - float(since) >= self.clear_after_s:
            self.state["open_cause"] = None
            self._save()

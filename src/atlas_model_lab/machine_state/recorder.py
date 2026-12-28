"""A light recorder: one reading every 30 seconds into a plain JSONL file, and nothing else.

It only reads. It asks the local specular-telemetry sampler for its latest numbers, and
optionally asks ``nvidia-smi`` for power, fan and clock. It stores numbers and a timestamp. It
never stores a process name, a window title, a file name, a model name or anything from a chat.

It is not installed and not scheduled by this repository. Run it by hand, for a fixed time:

    python -m atlas_model_lab.machine_state record --out <private folder> --minutes 60

The output folder must be outside every git work tree, because recordings of a real machine are
private and this repository is public.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from atlas_model_lab.machine_state.samples import Sample, from_sampler_payload

DEFAULT_URL = "http://127.0.0.1:9000/telemetry"
LLM_SLOTS_URL = "http://127.0.0.1:8095/slots"
INTERVAL_S = 30.0
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
# Every program this module starts is started with this flag, so no console window can ever
# appear, even when the recorder itself runs windowless under pythonw.
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def inside_git_work_tree(path: Path) -> bool:
    """True when ``path`` or any parent holds a ``.git`` entry."""

    current = path.resolve()
    return any((folder / ".git").exists() for folder in (current, *current.parents))


def lower_priority() -> None:
    """Ask the OS to run this process below normal priority, so a game or render wins."""

    try:
        if sys.platform == "win32":
            import ctypes

            kernel = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS)
        else:
            import os

            os.nice(10)
    except (OSError, AttributeError):
        pass


OWN_WORK_PROCESSES = ("blender.exe", "ffmpeg.exe", "handbrakecli.exe", "unrealeditor.exe")


def own_work_running() -> bool:
    """True when a known render tool is running. Only this yes or no is kept, never a name."""

    try:
        out = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"], capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=_NO_WINDOW,
        ).stdout.lower()
    except (OSError, subprocess.SubprocessError):
        return False
    return any(f'"{name}"' in out for name in OWN_WORK_PROCESSES)


def in_marked_span(folder: Path, ts: float) -> bool:
    """True when ``ts`` falls in a span listed in ``marks.json`` (``[[from_ts, to_ts], ...]``)."""

    try:
        spans = json.loads((folder / "marks.json").read_text(encoding="utf-8"))
        return any(float(a) <= ts <= float(b) for a, b in spans)
    except (OSError, ValueError, TypeError):
        return False


def read_llm_busy(url: str = LLM_SLOTS_URL, timeout_s: float = 2.0) -> bool | None:
    """Is Ramone's model server working on a request? Only this yes or no is kept.

    Reads the server's own ``/slots`` page over loopback. It starts no program and the answer's
    prompt text is never looked at or stored. None means the server could not be reached.
    """

    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
            slots = json.loads(response.read().decode("utf-8"))
        return any(bool(slot.get("is_processing")) for slot in slots if isinstance(slot, dict))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def read_gpu_extras(timeout_s: float = 3.0) -> dict[str, float | None]:
    """Power, fan and SM clock from ``nvidia-smi``; empty when it is missing or slow."""

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,fan.speed,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_NO_WINDOW,
        ).stdout.strip()
        power, fan, clock = (float(part) for part in out.split(","))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    return {"gpu_power_w": power, "gpu_fan_pct": fan, "gpu_clock_mhz": clock}


def fetch_sample(
    url: str = DEFAULT_URL, *, gpu_extras: bool = True, timeout_s: float = 5.0
) -> Sample | None:
    """One reading, or None when the sampler is down or its answer is incomplete."""

    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    sample = from_sampler_payload(payload, read_gpu_extras() if gpu_extras else None)
    if sample is not None and gpu_extras:
        sample = replace(sample, llm_busy=read_llm_busy())
    return sample


def append_sample(folder: Path, sample: Sample) -> Path:
    """Append one record to that UTC day's file and return the file."""

    day = datetime.fromtimestamp(sample.ts, UTC).strftime("%Y%m%d")
    path = folder / f"samples-{day}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(sample.to_record(), separators=(",", ":")) + "\n")
    return path


def record(
    folder: Path,
    *,
    minutes: float,
    url: str = DEFAULT_URL,
    gpu_extras: bool = True,
    interval_s: float = INTERVAL_S,
    fetch: Callable[[], Sample | None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    stop_file: Path | None = None,
    until_ts: float | None = None,
    mark_own_work: bool = False,
) -> int:
    """Record for a fixed number of minutes. Returns how many readings were saved."""

    if minutes <= 0:
        raise ValueError("minutes must be positive; the recorder never runs open-ended")
    if inside_git_work_tree(folder):
        raise ValueError(f"refusing to record inside a git work tree: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    reader = fetch or (lambda: fetch_sample(url, gpu_extras=gpu_extras))
    lower_priority()
    deadline = time.monotonic() + minutes * 60.0
    saved = 0
    last_ts = float("-inf")
    while time.monotonic() < deadline:
        if stop_file is not None and stop_file.exists():
            break
        if until_ts is not None and time.time() >= until_ts:
            break
        started = time.monotonic()
        sample = reader()
        if sample is not None and sample.ts > last_ts:
            if in_marked_span(folder, sample.ts) or (mark_own_work and own_work_running()):
                sample = replace(sample, excluded=True)
            append_sample(folder, sample)
            last_ts = sample.ts
            saved += 1
        sleep(max(0.0, interval_s - (time.monotonic() - started)))
    return saved

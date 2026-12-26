"""One plain Discord line about what is odd, limited so it cannot nag. Draft, switched off.

    python discord_alert.py --verdict verdict.json --state limiter.json            # prints only
    python discord_alert.py ... --send --channel <id>                              # real post

``--send`` only works when all of these hold: an ``enabled`` file beside the verdict, the
``DISCORD_BOT_TOKEN`` environment variable, a channel id, and the limiter saying yes. The only
host it will talk to is discord.com. It has no text-message path, by design.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from atlas_model_lab.machine_state.alerts import AlertLimiter, build_line

DISCORD_API = "https://discord.com/api/v10/channels/{channel}/messages"


def post_to_discord(channel: str, line: str, token: str) -> bool:
    if not channel.isdigit():
        raise ValueError("channel must be a numeric Discord channel id")
    request = urllib.request.Request(  # noqa: S310
        DISCORD_API.format(channel=channel),
        data=json.dumps({"content": line, "allowed_mentions": {"parse": []}}).encode(),
        headers={
            "Authorization": f"Bot {token}",
            "Content-Type": "application/json",
            "User-Agent": "atlas-machine-state (draft)",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            return 200 <= response.status < 300
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verdict", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--channel", default="")
    args = parser.parse_args(argv)

    try:
        verdict = json.loads(args.verdict.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("no verdict file; nothing to say")
        return 0
    now = time.time()
    if now - float(verdict.get("checked_at", 0)) > 600.0:
        print("verdict is stale; nothing to say")
        return 0
    limiter = AlertLimiter(args.state)
    line = build_line(verdict)
    if verdict.get("status") == "normal":
        limiter.decide(verdict, now, datetime.now())
        limiter.note_recovered(now)
    if line is None:
        print("nothing odd")
        return 0
    allowed, why = limiter.decide(verdict, now, datetime.now())
    if not allowed:
        print(f"would not send ({why}): {line}")
        return 0
    token = os.environ.get("DISCORD_BOT_TOKEN", "")
    if not (args.send and (args.verdict.parent / "enabled").exists() and token and args.channel):
        print(f"dry run: {line}")
        return 0
    print("sent" if post_to_discord(args.channel, line, token) else "send failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

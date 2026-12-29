"""Ramone machine_state: one read-only tool over one verdict file. Draft, switched off."""

from __future__ import annotations

try:
    from .machine_state import MACHINE_STATE_SCHEMA, handle_machine_state
except ImportError:
    from machine_state import MACHINE_STATE_SCHEMA, handle_machine_state


def register(ctx) -> None:
    ctx.register_tool(
        name="machine_state",
        toolset="ramone_machine_state",
        schema=MACHINE_STATE_SCHEMA,
        handler=handle_machine_state,
        emoji="🌡️",
    )

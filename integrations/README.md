# Integration drafts for the machine state engine

Draft code, switched off. Nothing here is installed, scheduled or wired to Ramone or Discord.
Turning any of it on is a separate decision for Atlas, one step at a time.

* `ramone-machine-state/` is a Hermes plugin with one read-only tool, `machine_state`. It reads
  `verdict.json` and nothing else. It stays off until an `enabled` file exists beside it.
* `discord_alert.py` makes at most one plain line, applies the nag limiter, and by default only
  prints it. Sending needs `--send`, an `enabled` file, a bot token in the environment and a
  channel id. It can only post to discord.com. There is no text-message path.

The checker that writes `verdict.json` is `python -m atlas_model_lab.machine_state check`.
Running it on a schedule is not done here.

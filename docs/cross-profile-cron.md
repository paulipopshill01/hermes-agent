# Cross-profile cron jobs

## Per-profile isolation (by design)

Cron is **per-profile by design** (issue #4707). Each profile owns its own cron store under its own
`HERMES_HOME`, and a profile-scoped gateway runs that profile's jobs under that same `HERMES_HOME`.
This is a deliberate isolation boundary: a job authored in profile `forge` lives in
`~/.hermes/profiles/forge/cron/jobs.json` and executes with `forge`'s `.env`, `config.yaml`, and
skills — never reaching into another profile's store or credentials.

See `cron/jobs.py` lines ~86–94 for the canonical statement of this design.

## The shared default store

The **default profile** (`HERMES_PROFILE=default`, `~/.hermes/cron/jobs.json`) hosts fleet-wide jobs
such as the JEV Kanban Triage job (`5d3f40defbe0`). These jobs are NOT present in individual
profile stores — when a profile-pinned session runs `hermes cron run 5d3f40defbe0`, the expected
response is "job not found," because the job lives in a different profile's store. This is the
isolation boundary working as intended, not a scope bug.

## Override: running a default-store job from another profile

To run or manage a default-store job from a profile-pinned session, use the explicit environment
override:

```sh
env -u HERMES_GATEWAY_PROFILE_PIN -u HERMES_SESSION_PROFILE \
    -u HERMES_HOME HERMES_PROFILE=default hermes cron <action> <job_id>
```

Replace `<action>` with `run`, `pause`, `resume`, `edit`, `remove`, or any other cron subcommand.

## CLI hint

When a profile-pinned `hermes cron run|pause|remove|resume|edit` command fails with "job not found,"
the CLI checks whether the job exists in the default store. If it does, a tip line is appended to
the error output showing the exact override command. This hint exists **only** in the interactive
CLI (`hermes cron ...` terminal output) — it is NOT injected into the `cronjob()` tool call
that agents use programmatically, so agent sessions in any profile see no change in behavior.

## Expected behaviour

A "job not found" response from a profile-pinned session against a job known to live in the default
store is expected behaviour, not a defect — unless the job is supposed to be profile-owned. The
hint and this documentation exist to make the distinction clear without changing the isolation
boundary itself.
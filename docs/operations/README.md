# Operations

Operational commands live in `deploy/`; small read-only checks live in
`scripts/`. Runtime state is under `logs/runtime/<runtime_id>/` and must be
preserved across a process restart or computer shutdown.

Before any runtime start, inspect the freeze and bundle preflight output. A
failed preflight is a safety state, not a reason to bypass the check.


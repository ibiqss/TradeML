# Research labs

New exploratory labs should live here when practical. Existing modules at the
`strategy_factory/` root remain as compatibility entry points; moving them
without updating imports and run manifests would recreate the path problem.

Every lab must hand its result to the research orchestrator. It must not write
an active strategy, live config or runtime state directly.


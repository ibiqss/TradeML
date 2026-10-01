# Worktree cleanup — 2026-08-15

The repository is intentionally split into source, immutable research runs,
runtime evidence, and archived history. This cleanup removes the last active
15M crypto artifacts without deleting evidence:

- `analysis/strategy_factory/high_vol_15m_rejection_lab.py`
- `analysis/reports/high_vol_15m_rejection_scan.json`

They now live under
`archive/research_legacy_15m_20260815/` with original paths and SHA-256 hashes.
The old tracked workbench, test, and precomputed 15M paths were already absent
from the working tree and remain historical deletions for the pending migration.

The active shadow boundary is now explicit:

- `analysis/strategy_factory/` — blueprint and research source
- `analysis/runs/<run_id>/` — immutable research/shadow bundle artifacts
- `analysis/reports/` — read-only exports and compatibility reports
- `logs/runtime/<runtime_id>/` — durable runtime state and audit evidence
- `archive/` — frozen material never loaded by runtime

Additional readability cleanup completed:

- superseded research `.bak` files moved to
  `archive/worktree_legacy_backups_20260815/` (runtime recovery backups were
  left in place);
- root coverage, optimizer log, editor artifact and Windows metadata moved to
  `archive/local_workspace_artifacts_20260815/`;
- generated research scratch is documented and ignored at
  `analysis/generated/`;
- current reports are indexed by `analysis/reports/INDEX.md`;
- tests have one repeatable runner and matrix at `scripts/run_test_matrix.ps1`
  and `tests/TEST_MATRIX.md`.

`.pytest_cache` is a protected local directory in this Windows workspace and
could not be removed by the current process; it is already ignored by pytest
and `.gitignore`. The repeatable test runner disables its recreation.

The optional `analysis/equity_research/` and `data/equity_research/` namespaces
are intentionally retained separately; they are not crypto shadow inputs and
are excluded from the active 15M path check. `tools/verify_layout.py` now flags
any future 15M-named path that appears outside the archive or that namespace.

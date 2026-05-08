# Failed Research Archive Manifest

Archive date: 2026-05-08

Reason:
- The archived research produced useful falsification evidence but no tradable 15m strategy.
- The active workspace is being reset around data, feature, backtest, and a strict strategy blueprint factory.

Archived groups:
- `analysis_probes/`: decision stack, range scalping, range absorption falsification, upper trap, and range box probe code.
- `analysis_reports/`: generated reports, trade tables, and probe outputs from the failed research branch.
- `analysis_root/decision_stack.py`: old feature-combination decision stack entrypoint.
- `tests/`: tests tied to the archived probe and decision stack modules.
- `evidence_runs/`: old hypothesis/probe/playbook ledger runs; data-audit and new strategy-workbench runs remain active.

Key decisions:
- Decision stack research is archived as strategy research, not deleted.
- Range scalping and upper-trap experiments remain evidence, not active strategy code.
- Data, feature layer, optimized backtest, scoring, audit, and evidence ledger remain active.

Replacement direction:
- New active strategy work must enter through `analysis/strategy_factory/`.
- A strategy idea must fill the full blueprint contract before any backtest work.
- Ideas in `analysis/strategy_factory/ideas/` are not executable strategies.

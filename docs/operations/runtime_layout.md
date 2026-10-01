# Runtime layout

Each runtime has its own directory:

```text
logs/runtime/<runtime_id>/
  runtime_store.sqlite3      durable event/state/checkpoint store
  decision_ledger.jsonl      fsynced compatibility/audit export
  research_paper_state.json  legacy/pause-compatible state export
  pause_marker.json          explicit pause/reconciliation marker
  replay_snapshots/          bounded input snapshots for deterministic replay
```

Runtime IDs are normally timeframe/sleeve scoped. Never merge two runtime
directories by hand. Use the runtime store and an explicit migration/rebuild
step so event IDs and hashes remain auditable.


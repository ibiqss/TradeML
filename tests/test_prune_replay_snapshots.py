import json

from live_trading.core.runtime_store import RuntimeStore
from scripts.prune_replay_snapshots import prune


def test_prune_retains_material_and_newest_snapshots(tmp_path):
    runtime = tmp_path / "shadow_paper_5m"
    snapshots = runtime / "replay_snapshots"
    snapshots.mkdir(parents=True)
    material = snapshots / "material.json"
    neutral = snapshots / "neutral.json"
    newest = snapshots / "newest.json"
    material.write_text("{}", encoding="utf-8")
    neutral.write_text("{}", encoding="utf-8")
    newest.write_text("{}", encoding="utf-8")

    RuntimeStore(runtime, runtime_id=runtime.name)
    events = [
        {
            "event_id": "neutral",
            "event_type": "signal_decision",
            "decision_state": "signal_none",
            "shadow": {"diverged": False},
            "replay_snapshot": "replay_snapshots/neutral.json",
        },
        {
            "event_id": "signal",
            "event_type": "signal_decision",
            "decision_state": "signal_none",
            "shadow_decision": {"signal": "LONG"},
            "replay_snapshot": "replay_snapshots/material.json",
        },
    ]
    (runtime / "decision_ledger.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in events),
        encoding="utf-8",
    )

    dry = prune(runtime, apply=False, keep_newest=1)
    assert dry["files_prunable"] == 1
    assert neutral.exists()

    applied = prune(runtime, apply=True, keep_newest=1)
    assert applied["files_after"] == 2
    assert material.exists()
    assert newest.exists()
    assert not neutral.exists()

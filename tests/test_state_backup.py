"""U8 server backup (2026-10-23 audit): snapshot contents, read-back check, retention, no lock / tmp files."""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import state_backup as sb  # noqa: E402


def test_snapshot_archives_sources_and_keeps_newest(tmp_path):
    src = tmp_path / "paper"
    (src / "legs").mkdir(parents=True)
    (src / "decisions.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (src / "legs" / "legs.json").write_text("{}", encoding="utf-8")
    (src / ".lock").write_text("", encoding="utf-8")
    (src / "ledger.json.tmp").write_text("half", encoding="utf-8")
    out = tmp_path / "bk"
    for i in range(4):
        man = sb.snapshot(out, {"crowd_paper": src}, keep=2, stamp=f"2026102{i}T023000Z")
    assert man["files"] == 2
    archives = sorted(p.name for p in out.glob("*.tar.gz"))
    assert archives == ["tradebot_state_20261022T023000Z.tar.gz", "tradebot_state_20261023T023000Z.tar.gz"]
    assert len(list(out.glob("*.json"))) == 2
    with tarfile.open(out / archives[-1]) as tar:
        assert sorted(tar.getnames()) == ["crowd_paper/decisions.jsonl", "crowd_paper/legs/legs.json"]
    assert json.loads((out / (archives[-1] + ".json")).read_text())["sha256"] == sb.sha256(out / archives[-1])


def test_missing_source_fails_loudly(tmp_path):
    try:
        sb.snapshot(tmp_path / "bk", {"x": tmp_path / "nope"})
    except FileNotFoundError:
        return
    raise AssertionError("missing source must fail")

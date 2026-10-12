"""Detached pipeline jobs record their command, output and exit status outside the launching session."""
import json
import sys
import time

from tools import detached_job


def test_detached_job_runs_with_env_and_records_its_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(detached_job, "JOBS", tmp_path)
    detached_job.start("probe", [sys.executable, "-c", "import os; print(os.environ['PROBE']); raise SystemExit(3)"], {"PROBE": "ok"})
    directory = next(tmp_path.iterdir())
    deadline = time.monotonic() + 60
    while not (directory / "exit.json").exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert json.loads((directory / "exit.json").read_text(encoding="utf-8"))["returncode"] == 3
    assert (directory / "stdout.log").read_text(encoding="utf-8").strip() == "ok"
    assert json.loads((directory / "job.json").read_text(encoding="utf-8"))["env"] == {"PROBE": "ok"}

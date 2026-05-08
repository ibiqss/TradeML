# -*- coding: utf-8 -*-

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import (  # noqa: E402
    dataset_evidence,
    feature_evidence,
    summarize_hypothesis_report,
    write_manifest,
)


def _tmp_dir(name: str) -> Path:
    path = ROOT / ".test_artifacts" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _canonical_df(n: int = 260) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 120.0, n)
    volume = np.linspace(100.0, 200.0, n)
    taker_ratio = 0.55 + np.sin(np.arange(n) / 10.0) * 0.05
    taker_buy = volume * taker_ratio
    quote_volume = volume * close
    taker_buy_quote = quote_volume * taker_ratio
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
            "num_trades": np.linspace(50, 120, n),
            "taker_buy_volume": taker_buy,
            "taker_sell_volume": volume - taker_buy,
            "taker_buy_quote_volume": taker_buy_quote,
            "taker_sell_quote_volume": quote_volume - taker_buy_quote,
            "taker_buy_ratio": taker_ratio,
            "delta_volume": taker_buy - (volume - taker_buy),
            "delta_ratio": (taker_buy - (volume - taker_buy)) / volume,
        }
    )


def test_dataset_and_feature_evidence_capture_fingerprints():
    tmp_path = _tmp_dir("evidence_fingerprints")
    data_dir = tmp_path / "historical"
    data_dir.mkdir()
    _canonical_df().to_parquet(data_dir / "SOLUSDT_15m.parquet", index=False)

    data = dataset_evidence("SOL", data_dir)
    features = feature_evidence("SOL", data_dir)

    assert data["rows"] == 260
    assert data["sha256"]
    assert features["feature_layer_version"] == "feature_layer_v1"
    assert features["readiness"]["status"] == "PASS"
    assert features["fingerprint"]


def test_write_manifest_creates_run_manifest():
    tmp_path = _tmp_dir("evidence_manifest")
    root = tmp_path
    data_dir = root / "data" / "historical"
    data_dir.mkdir(parents=True)
    _canonical_df().to_parquet(data_dir / "SOLUSDT_15m.parquet", index=False)

    path = write_manifest(
        root=root,
        run_id="test_run",
        run_type="unit",
        symbol="SOL",
        timeframe="15m",
        data_dir=data_dir,
        script="unit.py",
        params={"x": 1},
        result={"status": "PASS"},
    )

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert path == root / "analysis" / "runs" / "test_run" / "manifest.json"
    assert manifest["schema_version"] == "evidence_ledger_v1"
    assert manifest["data"]["rows"] == 260
    assert manifest["features"]["readiness"]["status"] == "PASS"
    assert manifest["result"]["status"] == "PASS"


def test_summarize_hypothesis_report_extracts_best_result():
    report = {
        "report": "HYPOTHESIS_LAB_BASELINE_V1",
        "ranking": ["b", "a"],
        "hypotheses": [
            {"name": "a", "full": {"score": -1}},
            {
                "name": "b",
                "full": {
                    "score": 0.5,
                    "total_trades": 10,
                    "total_pnl_pct": 2.0,
                    "profit_factor": 1.2,
                    "max_drawdown": 3.0,
                },
            },
        ],
    }

    summary = summarize_hypothesis_report(report)

    assert summary["best_hypothesis"] == "b"
    assert summary["best_score"] == 0.5
    assert summary["best_profit_factor"] == 1.2

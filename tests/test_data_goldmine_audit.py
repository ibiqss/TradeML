"""Unit tests for tools/data_goldmine_audit.py."""

from __future__ import annotations

import ast
import gzip
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import data_goldmine_audit as dga  # noqa: E402


def _write_xex_line(
    handle,
    ts: datetime,
    *,
    exchange: str = "okx",
    name: str = "account_ratio_contract_1H",
    symbol: str = "BTC",
    status: int = 200,
    body: str | None = '{"code":"0","data":[["1791921600000","1.23"]]}',
) -> None:
    rec = {
        "fetched_at": ts.isoformat(),
        "exchange": exchange,
        "name": name,
        "symbol": symbol,
        "url": f"https://example.invalid/{exchange}/{symbol}",
        "status": status,
        "body": body,
    }
    handle.write(json.dumps(rec) + "\n")


def _deribit_row(inst: str, *, bid: float | None = 0.01, ask: float | None = 0.012) -> dict:
    return {
        "instrument_name": inst,
        "bid_price": bid,
        "ask_price": ask,
        "mark_price": 0.011,
        "mid_price": 0.011,
        "mark_iv": 45.0,
        "underlying_price": 75000.0,
        "open_interest": 10.0,
        "volume_usd": 1000.0,
    }


def _write_deribit_line(
    handle,
    ts: datetime,
    *,
    currency: str = "BTC",
    status: int = 200,
    ok: bool = True,
    rows: list[dict] | None = None,
    error: str | None = None,
) -> None:
    if ok:
        rec = {
            "fetched_at": ts.isoformat(),
            "currency": currency,
            "status": status,
            "ok": True,
            "total": len(rows or []),
            "rows": rows if rows is not None else [],
        }
    else:
        rec = {
            "fetched_at": ts.isoformat(),
            "currency": currency,
            "status": status,
            "ok": False,
            "error": error or "upstream error",
        }
    handle.write(json.dumps(rec, separators=(",", ":")) + "\n")


def test_auditor_uses_python_stdlib_only():
    source = (TOOLS_DIR / "data_goldmine_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    stdlib_names = getattr(sys, "stdlib_module_names", set())
    if stdlib_names:
        non_stdlib = sorted(name for name in imported if name not in stdlib_names)
        assert non_stdlib == []


def test_missing_and_empty_directories_handled_gracefully(tmp_path: Path):
    missing_xex = dga.audit_xex_crowd(tmp_path / "does_not_exist_xex")
    missing_der = dga.audit_deribit_quotes(tmp_path / "does_not_exist_der")
    missing_liq = dga.audit_liquidation_archive(tmp_path / "does_not_exist_liq")

    for res in (missing_xex, missing_der, missing_liq):
        assert res["exists"] is False
        assert res["readiness_status"] == "MISSING"
        assert res["total_files"] == 0
        assert res["total_size_mb"] == 0.0

    empty_xex_dir = tmp_path / "empty_xex"
    empty_der_dir = tmp_path / "empty_der"
    empty_liq_dir = tmp_path / "empty_liq"
    empty_xex_dir.mkdir()
    empty_der_dir.mkdir()
    empty_liq_dir.mkdir()

    res_xex = dga.audit_xex_crowd(empty_xex_dir)
    res_der = dga.audit_deribit_quotes(empty_der_dir)
    res_liq = dga.audit_liquidation_archive(empty_liq_dir)

    assert res_xex["exists"] is True and res_xex["readiness_status"] == "COLLECTING"
    assert res_der["exists"] is True and res_der["readiness_status"] == "COLLECTING"
    assert res_liq["exists"] is True and res_liq["readiness_status"] == "COLLECTING"
    assert res_liq["heartbeat"]["freshness"] == "MISSING"


def test_audit_xex_crowd_hourly_gaps_errors_and_eta(tmp_path: Path):
    xex_dir = tmp_path / "xex_crowd"
    xex_dir.mkdir()
    base = datetime(2026, 10, 1, 0, 5, tzinfo=timezone.utc)

    # Hours present: 0, 1, [gap 2, 3], 4, [gap 5], 6 -> expected 7, observed 4, gap 3.
    f1 = xex_dir / "2026-10-01.jsonl"
    with f1.open("w", encoding="utf-8") as fh:
        _write_xex_line(fh, base + timedelta(hours=0), exchange="okx", symbol="BTC")
        _write_xex_line(fh, base + timedelta(hours=1), exchange="gate", symbol="ETH", status=429, body="rate limit")
        _write_xex_line(fh, base + timedelta(hours=4), exchange="bybit", symbol="SOL", status=200, body=None)
        _write_xex_line(
            fh,
            base + timedelta(hours=6),
            exchange="bitget",
            symbol="BTC",
            status=200,
            body='{"code":"40001","msg":"api error"}',
        )
        fh.write("{corrupt json line\n")

    # Add a .json array file on day 2 at hour 0 (extends span cleanly).
    day2 = datetime(2026, 10, 2, 0, 7, tzinfo=timezone.utc)
    f2 = xex_dir / "2026-10-02.json"
    f2.write_text(
        json.dumps(
            [
                {
                    "fetched_at": day2.isoformat(),
                    "exchange": "htx",
                    "name": "elite_account_ratio_60min",
                    "symbol": "ETH",
                    "status": 200,
                    "body": '{"status":"ok","data":{"list":[{"ts":1,"buy_ratio":0.5}]}}',
                }
            ]
        ),
        encoding="utf-8",
    )

    res = dga.audit_xex_crowd(xex_dir)
    assert res["exists"] is True
    assert res["total_files"] == 2
    assert res["total_size_bytes"] > 0
    assert res["unique_days"] == 2
    assert res["calendar_span_days"] == 2
    assert res["unique_exchanges"] == ["bitget", "bybit", "gate", "htx", "okx"]
    assert res["unique_symbols"] == ["BTC", "ETH", "SOL"]
    assert res["total_records"] == 6
    assert res["parse_errors"] == 1
    assert res["error_null_count"] == 4  # 429 + null body + api code!=0 + corrupt line
    assert res["error_null_ratio"] == round(4 / 6, 6)
    # From 2026-10-01 00:00 to 2026-10-02 00:00 = 25 expected hours; observed hours = {0,1,4,6,24} = 5.
    assert res["expected_hours"] == 25
    assert res["observed_hours"] == 5
    assert res["hourly_gap_count"] == 20
    assert res["longest_gap_hours"] == 17  # 06:00 -> next day 00:00 (hours 7..23 missing)
    assert res["hourly_coverage_pct"] == 20.0
    assert res["readiness_status"] == "COLLECTING"
    assert res["days_remaining_to_180"] == 178
    assert res["estimated_180d_date"] == (date(2026, 10, 2) + timedelta(days=178)).isoformat()


def test_audit_xex_crowd_readiness_thresholds(tmp_path: Path):
    # Pilot ready: 60 days, 1 hour per day (low hourly coverage still PILOT_READY).
    pilot_dir = tmp_path / "xex_pilot"
    pilot_dir.mkdir()
    start = datetime(2026, 1, 1, 0, 7, tzinfo=timezone.utc)
    for d in range(60):
        ts = start + timedelta(days=d)
        with (pilot_dir / f"{ts:%Y-%m-%d}.jsonl").open("w", encoding="utf-8") as fh:
            _write_xex_line(fh, ts)
    pilot_res = dga.audit_xex_crowd(pilot_dir)
    assert pilot_res["unique_days"] == 60
    assert pilot_res["readiness_status"] == "PILOT_READY"
    assert pilot_res["days_remaining_to_180"] == 120

    # 180 days but < 85% hourly coverage -> must NOT be READY_FOR_OOS.
    low_cov_dir = tmp_path / "xex_low_cov"
    low_cov_dir.mkdir()
    for d in range(180):
        ts = start + timedelta(days=d)
        with (low_cov_dir / f"{ts:%Y-%m-%d}.jsonl").open("w", encoding="utf-8") as fh:
            _write_xex_line(fh, ts)
    low_cov_res = dga.audit_xex_crowd(low_cov_dir)
    assert low_cov_res["unique_days"] == 180
    assert low_cov_res["hourly_coverage_pct"] < 85.0
    assert low_cov_res["readiness_status"] == "PILOT_READY"

    # 180 days with >= 85% hourly coverage -> READY_FOR_OOS.
    ready_dir = tmp_path / "xex_ready"
    ready_dir.mkdir()
    for d in range(180):
        day_dt = start + timedelta(days=d)
        with (ready_dir / f"{day_dt:%Y-%m-%d}.jsonl").open("w", encoding="utf-8") as fh:
            # 22 of 24 hours each day = 91.67% coverage >= 85%
            for h in range(22):
                _write_xex_line(fh, day_dt + timedelta(hours=h))
    ready_res = dga.audit_xex_crowd(ready_dir)
    assert ready_res["unique_days"] == 180
    assert ready_res["hourly_coverage_pct"] >= 85.0
    assert ready_res["readiness_status"] == "READY_FOR_OOS"
    assert ready_res["days_remaining_to_180"] == 0
    assert ready_res["estimated_180d_date"] is None


def test_audit_deribit_quotes_fridays_null_rate_and_readiness(tmp_path: Path):
    der_dir = tmp_path / "deribit_quotes"
    der_dir.mkdir()

    # 2026-10-02 is a Friday.
    fri1 = datetime(2026, 10, 2, 10, 0, 20, tzinfo=timezone.utc)
    thu = datetime(2026, 10, 1, 10, 0, 20, tzinfo=timezone.utc)
    fri1_other_hr = datetime(2026, 10, 2, 11, 0, 20, tzinfo=timezone.utc)
    fri2 = fri1 + timedelta(weeks=1)  # 2026-10-09 (dirty: ETH failed)
    fri3 = fri1 + timedelta(weeks=2)  # 2026-10-16 (dirty: all quotes null)

    with (der_dir / "2026-10-01.jsonl").open("w", encoding="utf-8") as fh:
        # Non-Friday 10:00 UTC should not count as Friday 10:00 snapshot.
        _write_deribit_line(fh, thu, currency="BTC", rows=[_deribit_row("BTC-09OCT26-75000-C")])

    with (der_dir / "2026-10-02.jsonl").open("w", encoding="utf-8") as fh:
        # Clean Friday 10:00 UTC with 1 null-bid row + 1 good row for BTC, and 1 good row for ETH.
        _write_deribit_line(
            fh,
            fri1,
            currency="BTC",
            rows=[
                _deribit_row("BTC-09OCT26-75000-C", bid=0.02, ask=0.022),
                _deribit_row("BTC-09OCT26-90000-C", bid=None, ask=0.002),
            ],
        )
        _write_deribit_line(
            fh,
            fri1,
            currency="ETH",
            rows=[_deribit_row("ETH-09OCT26-2500-C", bid=0.03, ask=0.033)],
        )
        # Non-10:00 Friday hour should not add another Friday 10:00 snapshot.
        _write_deribit_line(fh, fri1_other_hr, currency="BTC", rows=[])

    with (der_dir / "2026-10-09.jsonl").open("w", encoding="utf-8") as fh:
        _write_deribit_line(fh, fri2, currency="BTC", rows=[_deribit_row("BTC-16OCT26-75000-P")])
        _write_deribit_line(fh, fri2, currency="ETH", status=502, ok=False, error="bad gateway")

    with (der_dir / "2026-10-16.jsonl").open("w", encoding="utf-8") as fh:
        _write_deribit_line(
            fh,
            fri3,
            currency="BTC",
            rows=[_deribit_row("BTC-23OCT26-75000-C", bid=None, ask=None)],
        )

    res = dga.audit_deribit_quotes(der_dir)
    assert res["exists"] is True
    assert res["total_files"] == 4
    assert res["unique_days"] == 4
    assert res["unique_currencies"] == ["BTC", "ETH"]
    assert res["unique_friday_10_utc_snapshots"] == 3
    assert res["clean_friday_10_utc_snapshots"] == 1
    assert res["clean_friday_10_utc_dates"] == ["2026-10-02"]
    assert res["expected_fridays_in_span"] == 3
    assert res["friday_10_utc_coverage_pct"] == round(1 / 3 * 100.0, 2)
    assert res["total_snapshots"] == 7
    assert res["failed_snapshots"] == 1
    assert res["empty_snapshots"] == 1
    assert res["total_quote_rows"] == 6
    assert res["null_quote_rows"] == 2
    assert res["null_empty_quote_rate"] == round((2 + 1 + 1) / (6 + 1 + 1), 6)
    assert res["readiness_status"] == "COLLECTING"
    assert res["fridays_remaining_to_26"] == 25

    # Verify PILOT_READY (>= 8 clean Fridays) and READY_FOR_OOS (>= 26 clean Fridays).
    pilot_dir = tmp_path / "der_pilot"
    pilot_dir.mkdir()
    for w in range(8):
        dt_fri = fri1 + timedelta(weeks=w)
        with (pilot_dir / f"{dt_fri:%Y-%m-%d}.jsonl").open("w", encoding="utf-8") as fh:
            _write_deribit_line(fh, dt_fri, currency="BTC", rows=[_deribit_row("BTC-14NOV26-75000-C")])
    pilot_res = dga.audit_deribit_quotes(pilot_dir)
    assert pilot_res["clean_friday_10_utc_snapshots"] == 8
    assert pilot_res["readiness_status"] == "PILOT_READY"

    oos_dir = tmp_path / "der_oos"
    oos_dir.mkdir()
    for w in range(26):
        dt_fri = fri1 + timedelta(weeks=w)
        with (oos_dir / f"{dt_fri:%Y-%m-%d}.jsonl").open("w", encoding="utf-8") as fh:
            _write_deribit_line(fh, dt_fri, currency="BTC", rows=[_deribit_row("BTC-14NOV26-75000-C")])
    oos_res = dga.audit_deribit_quotes(oos_dir)
    assert oos_res["clean_friday_10_utc_snapshots"] == 26
    assert oos_res["readiness_status"] == "READY_FOR_OOS"
    assert oos_res["fridays_remaining_to_26"] == 0
    assert oos_res["estimated_ready_date"] is None


def test_audit_liquidation_archive_formats_heartbeat_and_disk_projection(tmp_path: Path):
    liq_dir = tmp_path / "stream_archive"
    fo_btc = liq_dir / "forceOrder" / "BTCUSDT"
    fo_eth = liq_dir / "forceOrder" / "ETHUSDT"
    fo_btc.mkdir(parents=True)
    fo_eth.mkdir(parents=True)

    ref_now = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
    hb_path = liq_dir / "liquidation_collector_heartbeat.json"
    hb_payload = {
        "schema_version": "liquidation_collector_heartbeat_v1",
        "status": "running",
        "updated_at": (ref_now - timedelta(minutes=5)).isoformat(),
        "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "total_archived": 42,
    }
    hb_path.write_text(json.dumps(hb_payload), encoding="utf-8")

    # Day 1 (.jsonl): real StreamArchiveWriter payload
    (fo_btc / "2026-10-01.jsonl").write_text(
        json.dumps(
            {
                "event_id": "abc",
                "archived_at": "2026-10-01T01:00:00+00:00",
                "stream": "forceOrder",
                "payload": {"e": "forceOrder", "E": 1790816400000, "o": {"s": "BTCUSDT", "S": "SELL"}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Day 2 (.jsonl.gz)
    with gzip.open(fo_eth / "2026-10-02.jsonl.gz", "wt", encoding="utf-8") as gz_fh:
        gz_fh.write(json.dumps({"payload": {"o": {"s": "ETHUSDT", "S": "BUY"}}}) + "\n")
    # Day 3 (.csv.gz)
    with gzip.open(fo_btc / "SOLUSDT_20261003.csv.gz", "wt", encoding="utf-8") as csv_fh:
        csv_fh.write("timestamp,symbol,quote_value\n2026-10-03T00:00:00Z,SOLUSDT,1500.0\n")
    # Day 4 (.parquet dummy binary bytes - parsed via metadata only without pyarrow)
    (fo_btc / "2026-10-04.parquet").write_bytes(b"PAR1dummybinarycontentPAR1")
    # Day 6 (no date in filename -> uses mtime fallback; skips day 5 so 5 unique days across 6-day span)
    mtime_file = fo_btc / "unscoped_dump.parquet"
    mtime_file.write_bytes(b"PAR1mtimefallbackPAR1")
    day6_ts = datetime(2026, 10, 6, 8, 0, tzinfo=timezone.utc).timestamp()
    os.utime(mtime_file, (day6_ts, day6_ts))

    res = dga.audit_liquidation_archive(liq_dir, now=ref_now)
    assert res["exists"] is True
    assert res["total_files"] == 5
    assert res["file_types"] == {".csv.gz": 1, ".jsonl": 1, ".jsonl.gz": 1, ".parquet": 2}
    assert res["heartbeat"]["found"] is True
    assert res["heartbeat"]["freshness"] == "FRESH"
    assert res["heartbeat"]["status"] == "running"
    assert res["heartbeat"]["age_minutes"] == 5.0
    assert res["heartbeat"]["content"]["total_archived"] == 42
    assert res["first_date"] == "2026-10-01"
    assert res["last_date"] == "2026-10-06"
    assert res["date_span_days"] == 6
    assert res["unique_days"] == 5
    assert res["daily_file_coverage_pct"] == round(5 / 6 * 100.0, 2)
    assert res["total_parsed_records"] == 3  # 1 jsonl + 1 jsonl.gz + 1 csv.gz data row
    assert res["parse_errors"] == 0
    assert set(["BTCUSDT", "ETHUSDT", "SOLUSDT"]).issubset(set(res["unique_symbols"]))
    assert res["disk_growth_mb_per_day"] > 0
    assert res["projected_days_to_80pct_45gb"] is not None
    assert res["projected_days_to_80pct_45gb_with_20gb_base"] is not None
    assert res["projected_days_to_80pct_45gb"] > res["projected_days_to_80pct_45gb_with_20gb_base"]
    assert res["readiness_status"] == "COLLECTING"

    # Stale heartbeat check (> 30 min) and corrupt heartbeat check
    hb_payload["updated_at"] = (ref_now - timedelta(minutes=45)).isoformat()
    hb_path.write_text(json.dumps(hb_payload), encoding="utf-8")
    stale_res = dga.audit_liquidation_archive(liq_dir, now=ref_now)
    assert stale_res["heartbeat"]["freshness"] == "STALE"

    hb_path.write_text("{corrupt heartbeat", encoding="utf-8")
    invalid_hb_res = dga.audit_liquidation_archive(liq_dir, now=ref_now)
    assert invalid_hb_res["heartbeat"]["freshness"] == "INVALID"


def test_liquidation_disk_growth_exact_math_and_readiness_tiers(tmp_path: Path):
    proj_dir = tmp_path / "disk_math"
    proj_dir.mkdir()
    # 5 consecutive days, 2 MiB per day = 10 MiB total.
    two_mib = 2 * 1024 * 1024
    for d in range(5):
        day = date(2026, 10, 1) + timedelta(days=d)
        (proj_dir / f"{day.isoformat()}.parquet").write_bytes(b"\x00" * two_mib)

    res = dga.audit_liquidation_archive(proj_dir, drive_gb=45.0, target_disk_pct=80.0)
    assert res["total_size_mb"] == 10.0
    assert res["disk_growth_mb_per_day"] == 2.0
    assert res["disk_target_gb"] == 36.0
    expected_days = round((36.0 * 1024.0 - 10.0) / 2.0, 1)
    expected_days_20gb = round((16.0 * 1024.0 - 10.0) / 2.0, 1)
    assert res["projected_days_to_80pct_45gb"] == expected_days
    assert res["projected_days_to_80pct_45gb_with_20gb_base"] == expected_days_20gb

    # Mixed sub-streams: stale old aggTrade should not break 180d forceOrder OOS readiness.
    oos_dir = tmp_path / "liq_oos"
    fo_dir = oos_dir / "forceOrder" / "BTCUSDT"
    agg_dir = oos_dir / "aggTrade"
    fo_dir.mkdir(parents=True)
    agg_dir.mkdir(parents=True)
    (agg_dir / "2026-01-01.parquet").write_bytes(b"PAR1")
    start_day = date(2026, 3, 1)
    for d in range(180):
        (fo_dir / f"{(start_day + timedelta(days=d)).isoformat()}.parquet").write_bytes(b"PAR1")

    oos_res = dga.audit_liquidation_archive(oos_dir)
    assert oos_res["coverage_scope"] == "forceOrder"
    assert oos_res["unique_days"] == 180
    assert oos_res["daily_file_coverage_pct"] == 100.0
    assert oos_res["readiness_status"] == "READY_FOR_OOS"

    # 60 unique days -> PILOT_READY; 180 unique days over 250-day span (<85% coverage) -> PILOT_READY
    pilot_liq = tmp_path / "liq_pilot"
    pilot_liq.mkdir()
    for d in range(60):
        (pilot_liq / f"{(start_day + timedelta(days=d)).isoformat()}.jsonl.gz").write_bytes(b"")
    pilot_liq_res = dga.audit_liquidation_archive(pilot_liq)
    assert pilot_liq_res["unique_days"] == 60
    assert pilot_liq_res["readiness_status"] == "PILOT_READY"

    sparse_liq = tmp_path / "liq_sparse_180"
    sparse_liq.mkdir()
    for i in range(180):
        # Spread 180 files across 240+ days (e.g. step by 1 or 2 days) -> <85% daily coverage.
        day = start_day + timedelta(days=i if i < 120 else i + 60)
        (sparse_liq / f"{day.isoformat()}.parquet").write_bytes(b"PAR1")
    sparse_res = dga.audit_liquidation_archive(sparse_liq)
    assert sparse_res["unique_days"] == 180
    assert sparse_res["daily_file_coverage_pct"] < 85.0
    assert sparse_res["readiness_status"] == "PILOT_READY"


def test_cli_writes_json_and_markdown_reports(tmp_path: Path, capsys):
    xex_dir = tmp_path / "xex"
    der_dir = tmp_path / "der"
    liq_dir = tmp_path / "liq"
    xex_dir.mkdir()
    der_dir.mkdir()
    liq_dir.mkdir()

    ts_fri = datetime(2026, 11, 6, 10, 0, 20, tzinfo=timezone.utc)
    with (xex_dir / "2026-11-06.jsonl").open("w", encoding="utf-8") as fh:
        _write_xex_line(fh, ts_fri)
    with (der_dir / "2026-11-06.jsonl").open("w", encoding="utf-8") as fh:
        _write_deribit_line(fh, ts_fri, currency="BTC", rows=[_deribit_row("BTC-13NOV26-75000-C")])
    (liq_dir / "2026-11-06.parquet").write_bytes(b"PAR1data")

    out_json = tmp_path / "reports" / "goldmine.json"
    out_md = tmp_path / "reports" / "goldmine.md"
    exit_code = dga.main(
        [
            "--xex-dir",
            str(xex_dir),
            "--deribit-dir",
            str(der_dir),
            "--liq-dir",
            str(liq_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--now",
            "2026-11-06T10:15:00Z",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    printed = json.loads(captured.out)
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert printed == written
    assert written["schema_version"] == dga.SCHEMA_VERSION
    assert set(written["streams"]) == {"xex_crowd", "deribit_quotes", "liquidation_archive"}

    md_text = out_md.read_text(encoding="utf-8")
    assert "# Proprietary Data Goldmine Readiness Audit" in md_text
    assert "## 1. Cross-Exchange Crowd (`xex_crowd`)" in md_text
    assert "## 2. Deribit Option Quotes (`deribit_quotes`)" in md_text
    assert "## 3. Liquidation & Stream Archive (`liquidation_archive`)" in md_text

    # Also verify direct script invocation via subprocess (as run on the Ubuntu server).
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "data_goldmine_audit.py"),
            "--xex-dir",
            str(xex_dir),
            "--deribit-dir",
            str(der_dir),
            "--liq-dir",
            str(liq_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    sub_json = json.loads(proc.stdout)
    assert sub_json["streams"]["deribit_quotes"]["clean_friday_10_utc_snapshots"] == 1

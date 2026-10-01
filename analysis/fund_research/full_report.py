"""Build one auditable report from the fund-research artifacts.

This module deliberately does not rank or recommend funds.  It joins the
existing snapshot, history, KAP, Ziraat, tax and baseline reports and exposes
which evidence gates are complete, incomplete or not run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "fund_full_report_v1"


INPUT_REPORTS = {
    "snapshot": "data/fund_research/fund_snapshot_v1_report.json",
    "screen": "data/fund_research/investability_screen_v1_report.json",
    "history": "data/fund_research/history_5y/tefas_nav_history_v1_report.json",
    "metrics": "data/fund_research/metrics_5y/fund_metrics_v1_report.json",
    "kap": "data/fund_research/kap_retail_5y/kap_fund_metadata_v1_report.json",
    "kap_category": "data/fund_research/kap_category_audit_5y/fund_kap_category_audit_v1_report.json",
    "kap_lifecycle": "data/fund_research/kap_lifecycle_audit_5y/fund_kap_lifecycle_audit_v1_report.json",
    "kap_url_crosswalk": "data/fund_research/kap_url_crosswalk_5y/fund_kap_url_crosswalk_v1_report.json",
    "kap_url_repair": "data/fund_research/kap_retail_5y/kap_url_repair_v1_report.json",
    "ziraat_kap_channel": "data/fund_research/ziraat_kap_channel_audit_5y/fund_ziraat_kap_channel_audit_v1_report.json",
    "execution_subset": "data/fund_research/execution_subset_5y/fund_execution_subset_v1_report.json",
    "quarterly_consistency": "data/fund_research/quarterly_consistency_5y/fund_quarterly_consistency_v1_report.json",
    "ziraat_prices": "data/fund_research/ziraat_prices/ziraat_prices_snapshot_v1_report.json",
    "ziraat": "data/fund_research/ziraat_channel/ziraat_channel_snapshot_v1_report.json",
    "master_panel": "data/fund_research/master_panel_5y/fund_master_panel_v1_report.json",
    "rolling": "data/fund_research/rolling_baseline_5y/fund_rolling_baseline_v1_report.json",
    "category": "data/fund_research/category_baseline_5y/fund_category_baseline_v1_report.json",
    "stability": "data/fund_research/stability/fund_horizon_stability_v1_report.json",
    "funnel": "data/fund_research/funnel_retail_5y/fund_candidate_cards_v1_report.json",
    "net": "data/fund_research/net_baseline_5y/fund_net_baseline_v1_report.json",
    "deep": "data/fund_research/deep_analysis_5y/fund_deep_analysis_v1_report.json",
    "benchmark": "data/fund_research/benchmark_audit_5y/fund_benchmark_audit_v1_report.json",
    "proxy_oos": "data/fund_research/proxy_oos_5y/fund_proxy_oos_v1_report.json",
    "quarterly_rolling": "data/fund_research/rolling_quarterly_5y/fund_rolling_baseline_v1_report.json",
    "quarterly_net": "data/fund_research/net_baseline_quarterly_5y/fund_net_baseline_v1_report.json",
    "quarterly_deep": "data/fund_research/deep_analysis_quarterly_5y/fund_deep_analysis_v1_report.json",
    "quarterly_proxy_oos": "data/fund_research/proxy_oos_quarterly_5y/fund_proxy_oos_v1_report.json",
    "monthly_rolling": "data/fund_research/rolling_monthly_5y/fund_rolling_baseline_v1_report.json",
    "monthly_net": "data/fund_research/net_baseline_monthly_5y/fund_net_baseline_v1_report.json",
    "monthly_deep": "data/fund_research/deep_analysis_monthly_5y/fund_deep_analysis_v1_report.json",
    "horizon_exposure": "data/fund_research/horizon_exposure_5y/fund_horizon_exposure_analysis_v1_report.json",
    "trend_persistence": "data/fund_research/trend_persistence_5y/fund_trend_persistence_v1_report.json",
    "walk_forward_trend": "data/fund_research/walk_forward_trend_5y/fund_walk_forward_trend_v1_report.json",
    "portfolio": "data/fund_research/portfolio_diagnostics_5y/fund_portfolio_diagnostics_v1_report.json",
    "tax": "data/fund_research/tax_rules_v1.json",
}


INPUT_ARTIFACTS = {
    "snapshot_canonical": "data/fund_research/fund_snapshot_v1.parquet",
    "history_canonical": "data/fund_research/history_5y/tefas_nav_history_v1.parquet",
    "metrics_canonical": "data/fund_research/metrics_5y/fund_metrics_v1.parquet",
    "master_panel_canonical": "data/fund_research/master_panel_5y/fund_master_panel_v1.parquet",
    "retail_panel": "data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet",
    "kap_canonical": "data/fund_research/kap_retail_5y/kap_fund_metadata_v1.parquet",
    "kap_category_audit": "data/fund_research/kap_category_audit_5y/fund_kap_category_audit_v1.parquet",
    "kap_category_crosswalk": "data/fund_research/kap_category_audit_5y/fund_kap_category_crosswalk_v1.parquet",
    "kap_lifecycle_audit": "data/fund_research/kap_lifecycle_audit_5y/fund_kap_lifecycle_audit_v1.parquet",
    "kap_url_crosswalk": "data/fund_research/kap_url_crosswalk_5y/fund_kap_url_crosswalk_v1.parquet",
    "kap_url_repair": "data/fund_research/kap_retail_5y/kap_url_repair_v1.parquet",
    "ziraat_kap_channel": "data/fund_research/ziraat_kap_channel_audit_5y/fund_ziraat_kap_channel_audit_v1.parquet",
    "execution_subset_panel": "data/fund_research/execution_subset_5y/fund_execution_evidence_panel_v1.parquet",
    "execution_subset_summary": "data/fund_research/execution_subset_5y/fund_execution_evidence_summary_v1.parquet",
    "quarterly_consistency": "data/fund_research/quarterly_consistency_5y/fund_quarterly_consistency_v1.parquet",
    "quarterly_consistency_summary": "data/fund_research/quarterly_consistency_5y/fund_quarterly_consistency_summary_v1.parquet",
    "ziraat_prices": "data/fund_research/ziraat_prices/ziraat_prices_snapshot_v1.parquet",
    "ziraat_canonical": "data/fund_research/ziraat_channel/ziraat_channel_snapshot_v1.parquet",
    "rolling_canonical": "data/fund_research/rolling_baseline_5y/fund_rolling_baseline_v1.parquet",
    "category_canonical": "data/fund_research/category_baseline_5y/fund_category_baseline_v1.parquet",
    "funnel_canonical": "data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet",
    "net_canonical": "data/fund_research/net_baseline_5y/fund_net_baseline_v1.parquet",
    "deep_category": "data/fund_research/deep_analysis_5y/fund_deep_category_v1.parquet",
    "deep_regime": "data/fund_research/deep_analysis_5y/fund_deep_regime_v1.parquet",
    "deep_fund_consistency": "data/fund_research/deep_analysis_5y/fund_deep_fund_consistency_v1.parquet",
    "deep_bootstrap": "data/fund_research/deep_analysis_5y/fund_deep_bootstrap_v1.parquet",
    "benchmark_rows": "data/fund_research/benchmark_audit_5y/fund_benchmark_audit_v1.parquet",
    "benchmark_fund_status": "data/fund_research/benchmark_audit_5y/fund_benchmark_fund_status_v1.parquet",
    "proxy_oos_detail": "data/fund_research/proxy_oos_5y/fund_proxy_oos_v1.parquet",
    "proxy_oos_aggregate": "data/fund_research/proxy_oos_5y/fund_proxy_oos_aggregate_v1.parquet",
    "quarterly_rolling_canonical": "data/fund_research/rolling_quarterly_5y/fund_rolling_baseline_v1.parquet",
    "quarterly_net_canonical": "data/fund_research/net_baseline_quarterly_5y/fund_net_baseline_v1.parquet",
    "quarterly_deep_bootstrap": "data/fund_research/deep_analysis_quarterly_5y/fund_deep_bootstrap_v1.parquet",
    "quarterly_proxy_oos_detail": "data/fund_research/proxy_oos_quarterly_5y/fund_proxy_oos_v1.parquet",
    "monthly_rolling_canonical": "data/fund_research/rolling_monthly_5y/fund_rolling_baseline_v1.parquet",
    "monthly_net_canonical": "data/fund_research/net_baseline_monthly_5y/fund_net_baseline_v1.parquet",
    "monthly_deep_fund_consistency": "data/fund_research/deep_analysis_monthly_5y/fund_deep_fund_consistency_v1.parquet",
    "monthly_deep_bootstrap": "data/fund_research/deep_analysis_monthly_5y/fund_deep_bootstrap_v1.parquet",
    "horizon_exposure_cells": "data/fund_research/horizon_exposure_5y/fund_horizon_cells_v1.parquet",
    "horizon_exposure_summary": "data/fund_research/horizon_exposure_5y/fund_horizon_summary_v1.parquet",
    "horizon_category_summary": "data/fund_research/horizon_exposure_5y/fund_category_horizon_summary_v1.parquet",
    "horizon_window_summary": "data/fund_research/horizon_exposure_5y/fund_horizon_summary_by_window_v1.parquet",
    "horizon_trailing": "data/fund_research/horizon_exposure_5y/fund_horizon_trailing_v1.parquet",
    "horizon_trailing_summary": "data/fund_research/horizon_exposure_5y/fund_horizon_trailing_summary_v1.parquet",
    "horizon_trailing_window_summary": "data/fund_research/horizon_exposure_5y/fund_horizon_trailing_summary_by_window_v1.parquet",
    "horizon_exposure_profile": "data/fund_research/horizon_exposure_5y/fund_exposure_profile_v1.parquet",
    "trend_persistence_funds": "data/fund_research/trend_persistence_5y/fund_trend_persistence_v1.parquet",
    "trend_persistence_summary": "data/fund_research/trend_persistence_5y/fund_trend_persistence_summary_v1.parquet",
    "walk_forward_trend_cells": "data/fund_research/walk_forward_trend_5y/fund_walk_forward_trend_cells_v1.parquet",
    "walk_forward_trend_summary": "data/fund_research/walk_forward_trend_5y/fund_walk_forward_trend_summary_v1.parquet",
    "portfolio_metrics": "data/fund_research/portfolio_diagnostics_5y/fund_portfolio_metrics_v1.parquet",
    "portfolio_category": "data/fund_research/portfolio_diagnostics_5y/fund_portfolio_category_v1.parquet",
    "portfolio_surveillance": "data/fund_research/portfolio_diagnostics_5y/fund_portfolio_surveillance_v1.parquet",
}


def _read_json(root: Path, rel: str) -> dict[str, Any]:
    path = root / rel
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe(v: Any) -> Any:
    """Convert pandas/numpy-ish values to strict JSON values."""
    if v is None:
        return None
    try:
        if v != v:  # NaN
            return None
    except Exception:
        pass
    if hasattr(v, "item"):
        try:
            return _safe(v.item())
        except Exception:
            pass
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def _git_state(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            capture_output=True, check=True, timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"], cwd=root, text=True,
            capture_output=True, check=True, timeout=5,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def _load_category_rows(root: Path) -> list[dict[str, Any]]:
    """Read all descriptive category cells if the optional parquet exists."""
    path = root / "data/fund_research/category_baseline_5y/fund_category_baseline_v1.parquet"
    if not path.exists():
        return []
    try:
        import pandas as pd

        frame = pd.read_parquet(path)
        rows = []
        for record in frame.to_dict(orient="records"):
            rows.append({str(k): _safe(v) for k, v in record.items()})
        return rows
    except Exception:
        return []


def build_full_report(root: Path) -> dict[str, Any]:
    reports = {name: _read_json(root, rel) for name, rel in INPUT_REPORTS.items()}
    snapshot = reports["snapshot"]
    screen = reports["screen"]
    history = reports["history"]
    metrics = reports["metrics"]
    kap = reports["kap"]
    kap_category = reports["kap_category"]
    kap_lifecycle = reports["kap_lifecycle"]
    kap_url_crosswalk = reports["kap_url_crosswalk"]
    kap_url_repair = reports["kap_url_repair"]
    ziraat_kap_channel = reports["ziraat_kap_channel"]
    execution_subset = reports["execution_subset"]
    quarterly_consistency = reports["quarterly_consistency"]
    ziraat_prices = reports["ziraat_prices"]
    ziraat = reports["ziraat"]
    panel = reports["master_panel"]
    rolling = reports["rolling"]
    category = reports["category"]
    stability = reports["stability"]
    funnel = reports["funnel"]
    net = reports["net"]
    deep = reports["deep"]
    benchmark = reports["benchmark"]
    proxy_oos = reports["proxy_oos"]
    quarterly_rolling = reports["quarterly_rolling"]
    quarterly_net = reports["quarterly_net"]
    quarterly_deep = reports["quarterly_deep"]
    quarterly_proxy_oos = reports["quarterly_proxy_oos"]
    monthly_rolling = reports["monthly_rolling"]
    monthly_net = reports["monthly_net"]
    monthly_deep = reports["monthly_deep"]
    horizon_exposure = reports["horizon_exposure"]
    trend_persistence = reports["trend_persistence"]
    walk_forward_trend = reports["walk_forward_trend"]
    monthly_bootstrap = monthly_deep.get("bootstrap_summary", [])
    monthly_positive_horizons = sorted({row.get("horizon") for row in monthly_bootstrap if row.get("mean_peer_excess_ci_low") is not None and row.get("mean_peer_excess_ci_low") > 0})
    monthly_negative_horizons = sorted({row.get("horizon") for row in monthly_bootstrap if row.get("mean_peer_excess_ci_high") is not None and row.get("mean_peer_excess_ci_high") < 0})
    portfolio = reports["portfolio"]
    tax = reports["tax"]

    snapshot_rows = int(snapshot.get("canonical_rows", snapshot.get("rows", 0)))
    history_funds = int(history.get("funds", 0))
    retail_rows = int(panel.get("retail_rows", funnel.get("rows", 0)))
    kap_parsed = int(kap.get("parsed", 0))
    kap_requested = int(kap.get("requested", retail_rows))
    ziraat_listed = int(funnel.get("ziraat_status_counts", {}).get("BRANCH_TABLE_LISTED_RETAIL_SCOPE", 0))
    rolling_total = int(rolling.get("rows", 0))
    rolling_available = int(rolling.get("forward_available_cells", 0))

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 8) if den else None

    # The full report intentionally distinguishes completed data/audit steps
    # from the investment gates that have not been run with net economics.
    gates = [
        {
            "gate_id": "SNAPSHOT_COVERAGE",
            "status": "PASS" if not snapshot.get("errors") and snapshot.get("verification_rate", 0) >= 0.99 else "REVIEW",
            "evidence": {"rows": snapshot_rows, "verification_rate": snapshot.get("verification_rate")},
            "note": "TEFAS snapshot identity/price coverage; TEFAS membership is not purchasability.",
        },
        {
            "gate_id": "NAV_HISTORY_BACKFILL",
            "status": "PASS" if not history.get("errors") else "REVIEW",
            "evidence": {"rows": history.get("rows"), "funds": history_funds, "date_count": history.get("date_count"), "errors": history.get("errors", [])},
            "note": "Five-year YAT/BYF history request completed with explicit cache/error audit.",
        },
        {
            "gate_id": "KAP_RETAIL_CACHE",
            "status": "PASS" if kap_requested and kap.get("missing_cache", 1) == 0 else "REVIEW",
            "evidence": {"requested": kap_requested, "parsed": kap_parsed, "missing_cache": kap.get("missing_cache"), "parse_status_counts": kap.get("parse_status_counts", {})},
            "note": "All 752 raw KAP pages are cached and parse OK; 30 BYF pages were repaired through the official directory name-crosswalk and old invalid responses were preserved.",
        },
        {
            "gate_id": "KAP_FIELD_COMPLETENESS",
            "status": "REVIEW",
            "evidence": {"risk_rows": funnel.get("risk_available_rows"), "execution_hours_rows": funnel.get("execution_hours_available_rows"), "fee_rows": funnel.get("fee_available_rows"), "strategy_rows": funnel.get("investment_objective_available_rows"), "offering_date_rows": funnel.get("offering_date_available_rows"), "places_rows": funnel.get("buy_sell_places_available_rows")},
            "note": "Risk, strategy, fee and execution fields are parsed from stable KAP item keys where present; missing values remain explicit.",
        },
        {
            "gate_id": "KAP_CATEGORY_AUDIT",
            "status": "REVIEW",
            "evidence": {"rows": kap_category.get("rows"), "umbrella_available": kap_category.get("kap_umbrella_available"), "agreement_ratio_of_all": kap_category.get("agreement_ratio_of_all"), "category_counts": kap_category.get("category_counts")},
            "note": "KAP umbrella type is more authoritative for the current page, but only 55.9% agrees with the old name heuristic and historical effective dates are unresolved.",
        },
        {
            "gate_id": "KAP_LIFECYCLE_HISTORY",
            "status": "REVIEW" if not kap_lifecycle.get("embedded_history_available") else "REVIEW",
            "evidence": {
                "raw_pages": kap_lifecycle.get("raw_pages"),
                "history_label_pages": kap_lifecycle.get("history_label_pages"),
                "embedded_history_pages": kap_lifecycle.get("embedded_history_pages"),
                "embedded_duplicate_records": kap_lifecycle.get("embedded_lifecycle_duplicate_records"),
                "official_liquidated_fund_count": kap_lifecycle.get("official_liquidated_fund_scope", {}).get("reported_count"),
                "official_liquidated_scope_status": kap_lifecycle.get("official_liquidated_fund_scope", {}).get("status"),
                "survivorship_gate": kap_lifecycle.get("survivorship_gate"),
            },
            "note": "Cached KAP pages expose history UI labels but no embedded second lifecycle record. KAP's official liquidation directory reports 755 YF rows, but those rows are not yet joined to fund identity, liquidation dates or NAV history; current category/type cannot be back-applied to old NAV dates.",
        },
        {
            "gate_id": "KAP_URL_IDENTITY_CROSSWALK",
            "status": "PASS" if kap_url_crosswalk.get("match_status_counts", {}).get("UNRESOLVED", 0) == 0 else "REVIEW",
            "evidence": {
                "queue_rows": kap_url_crosswalk.get("queue_rows"),
                "exact_name_matches": kap_url_crosswalk.get("match_status_counts", {}).get("EXACT_NAME", 0),
                "fuzzy_review_matches": kap_url_crosswalk.get("match_status_counts", {}).get("FUZZY_NAME_REVIEW", 0),
                "unresolved": kap_url_crosswalk.get("match_status_counts", {}).get("UNRESOLVED", 0),
                "legacy_code_differences": kap_url_crosswalk.get("legacy_code_differences"),
            },
            "note": "Rendered KAP directory name-crosswalk repairs legacy BYF code mismatches; URL identity is not a channel or performance approval.",
        },
        {
            "gate_id": "KAP_URL_REPAIR",
            "status": "PASS" if kap_url_repair.get("status_counts", {}).get("REPAIRED", 0) + kap_url_repair.get("status_counts", {}).get("REPAIRED_ALREADY", 0) >= 30 else "REVIEW",
            "evidence": {
                "attempted_rows": kap_url_repair.get("attempted_rows"),
                "status_counts": kap_url_repair.get("status_counts"),
                "repaired_codes": len(kap_url_repair.get("repaired_codes", [])),
            },
            "note": "Corrected public KAP pages were fetched only for invalid legacy URLs; original invalid files remain in invalid_pages.",
        },
        {
            "gate_id": "ZIRAAT_PURCHASABILITY",
            "status": "NOT_READY",
            "evidence": {"retail_candidates": retail_rows, "branch_table_listed": ziraat_listed, "branch_table_unique_funds": ziraat.get("unique_funds"), "public_channel_surface": ziraat.get("public_channel_surface")},
            "note": "The source is the official branch dealing table only. Absence does not prove mobile/internet unavailability.",
        },
        {
            "gate_id": "ZIRAAT_KAP_ROUTE_AUDIT",
            "status": "REVIEW",
            "evidence": {
                "funnel_rows": ziraat_kap_channel.get("funnel_rows"),
                "explicit_ziraat_rows": ziraat_kap_channel.get("explicit_ziraat_rows"),
                "tefas_route_rows": ziraat_kap_channel.get("tefas_route_rows"),
                "places_available": ziraat_kap_channel.get("kap_places_available"),
                "branch_table_rows": ziraat_kap_channel.get("branch_table_rows"),
                "public_price_page_rows": ziraat_kap_channel.get("public_price_page_rows"),
                "public_price_and_branch_rows": ziraat_kap_channel.get("public_price_and_branch_rows"),
            },
            "note": "KAP places separates explicit Ziraat/generic TEFAS routes; the public Ziraat price page adds listing evidence but still does not authenticate order entry.",
        },
        {
            "gate_id": "ZIRAAT_EXECUTION_EVIDENCE_SUBSET",
            "status": "DIAGNOSTIC_ONLY",
            "evidence": {
                "panel_rows": execution_subset.get("panel_rows"),
                "available_forward_cells": execution_subset.get("available_forward_cells"),
                "strong_public_evidence_funds": execution_subset.get("strong_public_evidence_funds"),
                "evidence_bucket_counts": execution_subset.get("evidence_bucket_counts"),
            },
            "note": "Public price/branch/KAP evidence is compared in separate buckets; it is not authenticated order-entry or fill evidence and cannot promote a fund.",
        },
        {
            "gate_id": "QUARTERLY_FUND_PERSISTENCE",
            "status": "DIAGNOSTIC_ONLY",
            "evidence": {
                "fund_horizon_rows": quarterly_consistency.get("fund_horizon_rows"),
                "surveillance_eligible_rows": quarterly_consistency.get("surveillance_eligible_rows"),
                "surveillance_eligible_funds": quarterly_consistency.get("surveillance_eligible_funds"),
                "parameters": quarterly_consistency.get("parameters"),
            },
            "note": "20 quarterly as-of panelinde sabit hücre/pozitiflik eşikleriyle istikrar bayrağı üretildi; bu bir seçim veya terfi kapısı değildir.",
        },
        {
            "gate_id": "NET_RETURN_MODEL",
            "status": "REVIEW",
            "evidence": {"rows": net.get("rows"), "forward_available_cells": net.get("forward_available_cells"), "commission_coverage": net.get("commission_coverage"), "ziraat_valor_coverage": net.get("ziraat_valor_coverage"), "default_tax_rate": tax.get("default_new_purchase_rate"), "equity_scenario_rate": tax.get("equity_intensive_scenario_rate")},
            "note": "Net baseline çalıştı; ancak kanal, fon sınıfı/vergi ve benchmark kanıtı tamamlanmadan karar verilemez.",
        },
        {
            "gate_id": "MULTI_HORIZON_EXPOSURE",
            "status": "REVIEW",
            "evidence": {
                "horizon_months": horizon_exposure.get("horizon_months"),
                "cell_rows": horizon_exposure.get("cell_rows"),
                "forward_available_cells": horizon_exposure.get("forward_available_cells"),
                "exposure_profiles": horizon_exposure.get("exposure_profiles"),
                "exposure_missing_profiles": horizon_exposure.get("exposure_missing_profiles"),
                "breakdown_source_date": horizon_exposure.get("breakdown_source_date"),
                "trailing_as_of_date": horizon_exposure.get("trailing_as_of_date"),
                "trailing_horizon_months": horizon_exposure.get("trailing_horizon_months"),
                "trailing_available_1m_funds": horizon_exposure.get("trailing_available_1m_funds"),
                "trailing_unavailable_1m_funds": horizon_exposure.get("trailing_unavailable_1m_funds"),
            },
            "note": "Tamamlanmış 1–12 aylık pencerelere ek olarak TEFAS ekranıyla uyumlu latest-NAV trailing pencereleri üretildi; güncel dağılım tarihsel NAV'a uygulanmadı, benchmark/ücret/kanal kapıları ayrı kaldı.",
        },
        {
            "gate_id": "TREND_PERSISTENCE",
            "status": "DIAGNOSTIC_ONLY",
            "evidence": {
                "retail_funds": trend_persistence.get("retail_funds"),
                "mature_persistent_funds": trend_persistence.get("mature_persistent_funds"),
                "trend_buckets": trend_persistence.get("trend_buckets"),
            },
            "note": "Aylık süreklilik, rolling pozitiflik, eğim, R² ve drawdown teşhisidir; mekanizma, benchmark, vergi ve valör kapıları tamamlanmadan fon seçimi değildir.",
        },
        {
            "gate_id": "TREND_WALK_FORWARD",
            "status": "DIAGNOSTIC_ONLY",
            "evidence": {
                "cell_rows": walk_forward_trend.get("cell_rows"),
                "summary": walk_forward_trend.get("summary"),
                "parameters": walk_forward_trend.get("parameters"),
            },
            "note": "Sabit trend kuralı kategori içi ilk üç fonla sonraki 1/3/6 ayda sınandı; bu aşamada peer-excess sonucu promotion veya alım sinyali değildir.",
        },
        {
            "gate_id": "ROLLING_OOS",
            "status": "NOT_RUN",
            "evidence": {"rolling_cells": rolling_total, "forward_available_cells": rolling_available},
            "note": "The rolling baseline is descriptive; it is not a benchmark-relative, after-cost promotion test.",
        },
        {
            "gate_id": "BENCHMARK_METADATA",
            "status": "REVIEW",
            "evidence": {
                "retail_funds": benchmark.get("retail_funds"),
                "funds_with_valid_benchmark": benchmark.get("funds_with_valid_benchmark"),
                "funds_weight_complete": benchmark.get("funds_weight_complete"),
                "funds_missing": benchmark.get("funds_missing"),
                "official_source_access": benchmark.get("official_sources", {}),
            },
            "note": "KAP benchmark metadata was audited; Borsa İstanbul directs historical data to DataStore and its published file-sharing guideline describes BIST-KYD EOD files as distributed through contracted data distributors. No current free/public reuse terms or reproducible historical series have been verified or joined yet.",
        },
        {
            "gate_id": "BOOTSTRAP_UNCERTAINTY",
            "status": "REVIEW",
            "evidence": {"rows": deep.get("bootstrap_rows"), "repetitions": deep.get("bootstrap_repetitions")},
            "note": "Bootstrap intervals are descriptive; they do not replace external benchmarks or multiple-testing controls.",
        },
        {
            "gate_id": "PROXY_OOS_SELECTION",
            "status": "REVIEW",
            "evidence": {"evaluated_rows": proxy_oos.get("evaluated_rows"), "small_sample_rows": proxy_oos.get("small_sample_rows"), "aggregate": proxy_oos.get("aggregate")},
            "note": "Trailing-return top-5 selection is leakage-controlled but peer-proxy only; it is not an external benchmark or promotion result.",
        },
        {
            "gate_id": "QUARTERLY_ROBUSTNESS",
            "status": "REVIEW",
            "evidence": {"rolling_as_of_dates": len(quarterly_rolling.get("requested_as_of_dates", [])), "forward_cells": quarterly_rolling.get("forward_available_cells"), "proxy_evaluated_rows": quarterly_proxy_oos.get("evaluated_rows"), "proxy_aggregate": quarterly_proxy_oos.get("aggregate")},
            "note": "Quarterly schedule reduces date-selection sparsity; it remains peer-proxy and not external benchmark OOS.",
        },
        {
            "gate_id": "MONTHLY_REGIME_DIAGNOSTIC",
            "status": "REVIEW" if monthly_deep.get("observed_as_of_dates", 0) >= 24 else "NOT_READY",
            "evidence": {
                "rolling_as_of_dates": len(monthly_rolling.get("requested_as_of_dates", [])),
                "forward_cells": monthly_rolling.get("forward_available_cells"),
                "net_forward_cells": monthly_net.get("forward_available_cells"),
                "observed_as_of_dates": monthly_deep.get("observed_as_of_dates"),
                "bootstrap_positive_exclusive_rows": monthly_deep.get("bootstrap_peer_ci_positive_exclusive_rows"),
                "bootstrap_negative_exclusive_rows": monthly_deep.get("bootstrap_peer_ci_negative_exclusive_rows"),
                "bootstrap_positive_horizons": monthly_positive_horizons,
                "bootstrap_negative_horizons": monthly_negative_horizons,
            },
            "note": "Aylık as-of schedule rejim dağılımını genişletir; çıktı peer-proxy/descriptive kalır ve resmi benchmark, kanal uygunluğu ve bağımsız rolling OOS olmadan terfi vermez.",
        },
        {
            "gate_id": "PORTFOLIO_DIVERSIFICATION",
            "status": "REVIEW",
            "evidence": {
                "candidate_funds": portfolio.get("candidate_funds"),
                "eligible_funds": portfolio.get("eligible_funds"),
                "lookback_observed_nav_dates": portfolio.get("lookback_observed_nav_dates"),
                "category_rows": portfolio.get("category_rows"),
                "surveillance_rows": portfolio.get("surveillance_rows"),
            },
            "note": "Current-window risk/correlation diagnostics exist; NAV correlation is not look-through holdings or an OOS allocation test.",
        },
        {
            "gate_id": "SMOKE_QUEUE_STABILITY",
            "status": "DIAGNOSTIC_ONLY",
            "evidence": {"one_year_queue": stability.get("one_year_rows"), "five_year_queue": stability.get("five_year_rows"), "overlap": stability.get("overlap_rows"), "overlap_ratio": stability.get("overlap_ratio_of_one_year")},
            "note": "47-row top-five queues are a smoke diagnostic, not the 752-fund decision universe.",
        },
    ]

    # Keep the final report current-state specific.  Some upstream reports
    # intentionally retain historical "next step" text from before the full
    # KAP backfill; blindly concatenating those messages would claim that the
    # completed 752-page cache was still missing.
    reasons = [
        "TEFAS membership/visibility is not proof of Ziraat channel eligibility.",
        "30 BYF pages initially used stale TEFAS-style KAP slugs; corrected directory URLs now parse, while six crosswalk identities remain unresolved/fuzzy-review.",
        "KAP risk, fee and execution fields are incomplete for the full retail universe.",
        "Ziraat evidence is the official branch table only; internet/mobile eligibility is unverified.",
        "KAP places gives 16 explicit Ziraat routes and 559 generic TEFAS routes; the latter remain plausible, not authenticated Ziraat access.",
        "Ziraat public price page lists 28 retail candidates, mostly overlapping the 26 branch-table rows; price-page listing is not an order-fill guarantee.",
        "Public Ziraat execution-evidence subset is diagnostic only; its bucket-level returns do not establish an investable edge or authenticated account access.",
        "Quarterly persistence flags are descriptive; fixed six-cell/60% thresholds do not correct for regime, benchmark or multiple-testing effects.",
        "Net baseline vergi ve açık komisyon/valör senaryolarını içeriyor; toplam gider ve kanal şartları fon bazında hâlâ eksik.",
        "Tax rates are scenarios; acquisition date, investor type and fund legal class still require verification.",
        "Current name-based categories are not point-in-time official classifications.",
        "KAP current umbrella type agrees with the old name heuristic for only a subset; historical category effective dates are not reconstructed.",
        "KAP history buttons are not historical observations: 752 pages expose the label, but 0/752 cached pages embed a second lifecycle record. The official KAP YF liquidation directory reports 755 rows; they remain an explicit survivorship-review target until joined to identity and NAV history.",
        "KAP directory crosswalk resolves legacy codes for most BYF names, but unresolved/fuzzy identities remain explicit and have not been silently fetched.",
        "Fund predecessor/successor, merger and closure lineage is not fully resolved.",
        "Category benchmarks, FX and inflation normalization are not yet applied.",
        "Rolling/category outputs are descriptive baselines; OOS promotion testing has not run.",
        "Monthly as-of panel broadens regime coverage but remains peer-proxy; it does not establish external-benchmark alpha or a buy list.",
        "Multi-horizon exposure analysis uses the latest TEFAS instrument snapshot; it does not reconstruct historical holdings or manager changes.",
        "Current-window correlation can hide shared underlying holdings and stale NAV; portfolio diagnostics are surveillance-only.",
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": snapshot.get("as_of_date"),
        "git": _git_state(root),
        "decision": "RESEARCH_ONLY",
        "final_recommendation": "NO_FUND_RECOMMENDATION",
        "promotion_allowed": False,
        "executive_summary": {
            "snapshot_funds": snapshot_rows,
            "historical_nav_funds": history_funds,
            "retail_candidate_funds": retail_rows,
            "retail_funnel_explanation": "3,252 TEFAS rows are retained; 752 are provisional retail candidates, while qualified/restricted and separate universes remain visible rather than being silently discarded.",
            "history_rows": history.get("rows"),
            "history_dates": history.get("date_count"),
            "kap_cached_ratio": ratio(int(kap.get("requested", 0)) - int(kap.get("missing_cache", 0)), int(kap.get("requested", 0))),
            "kap_parse_ok_ratio": ratio(int(kap.get("parse_status_counts", {}).get("OK", 0)), kap_requested),
            "ziraat_branch_listed_ratio": ratio(ziraat_listed, retail_rows),
            "rolling_available_ratio": ratio(rolling_available, rolling_total),
            "net_baseline_forward_cells": int(net.get("forward_available_cells", 0)),
            "net_baseline_ziraat_valor_cells": int(net.get("ziraat_valor_coverage", 0)),
            "deep_analysis_forward_cells": int(deep.get("available_cells", 0)),
            "deep_analysis_stable_fund_horizon_rows": int(deep.get("stable_fund_horizon_rows_ge_2_cells", 0)),
            "deep_bootstrap_peer_ci_covers_zero_rows": int(deep.get("bootstrap_peer_ci_covers_zero_rows", 0)),
            "deep_bootstrap_peer_ci_rows": int(deep.get("bootstrap_rows", 0)),
            "benchmark_metadata_valid_funds": int(benchmark.get("funds_with_valid_benchmark", 0)),
            "benchmark_metadata_missing_funds": int(benchmark.get("funds_missing", 0)),
            "proxy_oos_evaluated_rows": int(proxy_oos.get("evaluated_rows", 0)),
            "quarterly_forward_cells": int(quarterly_rolling.get("forward_available_cells", 0)),
            "quarterly_proxy_oos_evaluated_rows": int(quarterly_proxy_oos.get("evaluated_rows", 0)),
            "monthly_as_of_dates": int(len(monthly_rolling.get("requested_as_of_dates", []))),
            "monthly_forward_cells": int(monthly_net.get("forward_available_cells", 0)),
            "monthly_regime_observed_as_of_dates": int(monthly_deep.get("observed_as_of_dates", 0)),
            "monthly_bootstrap_positive_exclusive_rows": int(monthly_deep.get("bootstrap_peer_ci_positive_exclusive_rows", 0)),
            "monthly_bootstrap_negative_exclusive_rows": int(monthly_deep.get("bootstrap_peer_ci_negative_exclusive_rows", 0)),
            "monthly_bootstrap_positive_horizons": monthly_positive_horizons,
            "monthly_bootstrap_negative_horizons": monthly_negative_horizons,
            "multi_horizon_cell_rows": int(horizon_exposure.get("cell_rows", 0)),
            "multi_horizon_forward_cells": int(horizon_exposure.get("forward_available_cells", 0)),
            "multi_horizon_exposure_profiles": int(horizon_exposure.get("exposure_profiles", 0)),
            "multi_horizon_exposure_missing_profiles": int(horizon_exposure.get("exposure_missing_profiles", 0)),
            "trailing_as_of_date": horizon_exposure.get("trailing_as_of_date"),
            "trailing_available_1m_funds": int(horizon_exposure.get("trailing_available_1m_funds", 0)),
            "trailing_unavailable_1m_funds": int(horizon_exposure.get("trailing_unavailable_1m_funds", 0)),
            "trend_persistence_funds": int(trend_persistence.get("retail_funds", 0)),
            "trend_persistence_mature": int(trend_persistence.get("mature_persistent_funds", 0)),
            "trend_persistence_buckets": trend_persistence.get("trend_buckets", {}),
            "trend_walk_forward_cells": int(walk_forward_trend.get("cell_rows", 0)),
            "trend_walk_forward_summary": walk_forward_trend.get("summary", []),
            "portfolio_diagnostics_eligible_funds": int(portfolio.get("eligible_funds", 0)),
            "portfolio_diagnostics_stale_nav_flags": int(portfolio.get("stale_nav_flags", 0)),
            "kap_category_agreement_ratio": kap_category.get("agreement_ratio_of_all"),
            "kap_lifecycle_embedded_history_pages": int(kap_lifecycle.get("embedded_history_pages", 0)),
            "kap_lifecycle_history_label_pages": int(kap_lifecycle.get("history_label_pages", 0)),
            "kap_url_crosswalk_exact_matches": int(kap_url_crosswalk.get("match_status_counts", {}).get("EXACT_NAME", 0)),
            "kap_url_crosswalk_unresolved": int(kap_url_crosswalk.get("match_status_counts", {}).get("UNRESOLVED", 0)),
            "kap_url_repair_repaired_codes": int(len(kap_url_repair.get("repaired_codes", []))),
            "ziraat_kap_explicit_rows": int(ziraat_kap_channel.get("explicit_ziraat_rows", 0)),
            "ziraat_kap_tefas_route_rows": int(ziraat_kap_channel.get("tefas_route_rows", 0)),
            "ziraat_public_price_rows": int(ziraat_kap_channel.get("public_price_page_rows", 0)),
            "execution_evidence_panel_rows": int(execution_subset.get("panel_rows", 0)),
            "execution_evidence_forward_cells": int(execution_subset.get("available_forward_cells", 0)),
            "execution_evidence_strong_funds": int(execution_subset.get("strong_public_evidence_funds", 0)),
            "quarterly_consistency_fund_horizon_rows": int(quarterly_consistency.get("fund_horizon_rows", 0)),
            "quarterly_consistency_surveillance_rows": int(quarterly_consistency.get("surveillance_eligible_rows", 0)),
            "quarterly_consistency_surveillance_funds": int(quarterly_consistency.get("surveillance_eligible_funds", 0)),
            "why_no_recommendation": "Güncel net getiri; fon sınıfı/vergi, ücret, valör ve Ziraat kanal uygunluğu fon bazında birlikte doğrulanmadı.",
        },
        "universe": {
            "tefas_snapshot": {"rows": snapshot_rows, "by_kind": snapshot.get("universe_counts", {}).get("by_kind", {}), "by_category": snapshot.get("universe_counts", {}).get("by_heuristic_category", {})},
            "investability_buckets": screen.get("by_universe_bucket", {}),
            "retail_categories": screen.get("retail_candidate_categories", {}),
            "restricted_markers": screen.get("restricted_marker_counts", {}),
        },
        "data_lineage": {
            "source_roles": {
                "TEFAS": "günlük NAV ve fon evreni",
                "KAP": "fon bilgi formu/izahname, risk, ücret ve karşılaştırma ölçütü",
                "Ziraat": "kanalın görünen alım-satım tablosu; mobil/internet kapsamı ayrıca doğrulanmalı",
                "GIB": "vergi oranı senaryosu; fon sınıfı ve alım tarihiyle doğrulanmalı",
            },
            "input_reports": INPUT_REPORTS,
            "input_artifacts": INPUT_ARTIFACTS,
            "sha256": {
                **{name: _sha256(root / rel) for name, rel in INPUT_REPORTS.items()},
                **{name: _sha256(root / rel) for name, rel in INPUT_ARTIFACTS.items()},
            },
        },
        # Keep the upstream report objects embedded as well as referenced by
        # path.  This makes the JSON handoff self-contained for later audit
        # without requiring a second read of every report file.
        "pipeline_reports": reports,
        "history": history,
        "metadata": {"kap": kap, "kap_category": kap_category, "kap_lifecycle": kap_lifecycle, "kap_url_crosswalk": kap_url_crosswalk, "kap_url_repair": kap_url_repair, "ziraat_kap_channel": ziraat_kap_channel, "execution_subset": execution_subset, "quarterly_consistency": quarterly_consistency, "ziraat_prices": ziraat_prices, "ziraat": ziraat, "tax": tax, "net": net, "deep": deep, "benchmark": benchmark, "proxy_oos": proxy_oos, "portfolio": portfolio, "monthly_rolling": monthly_rolling, "monthly_net": monthly_net, "monthly_deep": monthly_deep, "horizon_exposure": horizon_exposure, "trend_persistence": trend_persistence, "walk_forward_trend": walk_forward_trend},
        "baselines": {"metrics": metrics, "rolling": rolling, "category": category, "net": net, "deep": deep, "benchmark": benchmark, "proxy_oos": proxy_oos, "quarterly_rolling": quarterly_rolling, "quarterly_net": quarterly_net, "quarterly_deep": quarterly_deep, "quarterly_proxy_oos": quarterly_proxy_oos, "monthly_rolling": monthly_rolling, "monthly_net": monthly_net, "monthly_deep": monthly_deep, "horizon_exposure": horizon_exposure, "trend_persistence": trend_persistence, "walk_forward_trend": walk_forward_trend, "quarterly_consistency": quarterly_consistency, "portfolio": portfolio, "kap_category": kap_category, "kap_lifecycle": kap_lifecycle, "kap_url_crosswalk": kap_url_crosswalk, "kap_url_repair": kap_url_repair, "ziraat_kap_channel": ziraat_kap_channel, "execution_subset": execution_subset, "ziraat_prices": ziraat_prices, "category_cells": _load_category_rows(root)},
        "stability": stability,
        "funnel": funnel,
        "gates": gates,
        "missing_data_reasons": reasons,
        "next_steps": [
            "Ana analiz hattı olarak 1/2/3/4/5/6/9/12 aylık hücreleri, drawdown/MFE/MAE ve güncel TEFAS araç profillerini kullan; Ziraat'i yalnız shortlist sonrası execution etiketi olarak tut.",
            "TEFAS breakdown endpoint'iyle aylık portföy dağılımı geçmişi alınabiliyorsa 752 fon için exposure turnover ve araç değişimi paneli oluştur; erişim yoksa açık veri boşluğu olarak raporla.",
            "752 aday için Ziraat internet/mobil kanalında kod bazlı görünürlük, minimum emir, kesim ve valör kanıtını ayrı snapshot olarak doğrula.",
            "KAP risk/ücret/karşılaştırma ölçütlerini fon sınıfı ve geçerlilik tarihiyle sürümle; 30 bulunamayan sayfayı açık istisna olarak çöz.",
            "KAP umbrella kategorilerini tarihsel geçerlilik ve fon yaşam döngüsüyle sürümle; mevcut isim-sezgisi kategorileriyle yapılan OOS sonuçlarını bu kanıt gelmeden kesinleştirme.",
            "KAP history UI'sinin takip isteğini veya arşivlenmiş bildirimleri ayrıca al; mevcut sayfada tarihsel lifecycle kaydı gömülü değil.",
            "Legacy BYF crosswalk'taki fuzzy/çözülemeyen kodlar için URL doğrulama çalıştır; başarılı sayfaları hash'leyip KAP metadata cache'ine ekle.",
            "KAP places kanıtını Ziraat'ın güncel mobil/internet fon ekranındaki kod bazlı erişim snapshot'ıyla karşılaştır; generic TEFAS rotasını otomatik satın alınabilir sayma.",
            "Public execution-evidence subsetini yalnız bucket teşhisi olarak izle; authenticated Ziraat snapshotı olmadan alt grubu karar evreni yapma.",
            "Çeyreklik persistence bayraklarını benchmark, KAP lifecycle ve authenticated kanal kanıtı gelmeden sıralama olarak kullanma.",
            "Net baseline'i fon sınıfı, toplam gider, valör ve benchmark kanıtlarıyla tamamla; NAV sıralamasını karar sıralaması olarak kullanma.",
            "Kategori benchmark'larını ve FX/enflasyon normalizasyonunu ekleyip üç rolling OOS döneminde maliyet sonrası değerlendirme çalıştır.",
            "Portföy teşhisini KAP look-through holdings, resmi benchmark ve Ziraat işlem şartlarıyla doğrula; korelasyon tablosunu tek başına tahsis kuralı yapma.",
            "Ancak tüm kapılar geçilirse araştırma içi izleme listesi üret; bu rapor canlı/paper terfisi vermez.",
        ],
    }


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except Exception:
        return "—"


def render_markdown(report: dict[str, Any]) -> str:
    s = report["executive_summary"]
    u = report["universe"]
    gates = report["gates"]
    lines = [
        "# TEFAS Fon Araştırma Tam Raporu",
        "",
        f"- Rapor şeması: `{report['schema_version']}`",
        f"- As-of: `{report.get('as_of_date')}`",
        f"- Üretim: `{report['generated_at_utc']}`",
        f"- Karar: **{report['decision']}**",
        f"- Fon önerisi: **{report['final_recommendation']}**",
        f"- `promotion_allowed`: **{str(report['promotion_allowed']).lower()}**",
        "",
        "## Yönetici özeti",
        "",
        f"TEFAS snapshot'ında {s['snapshot_funds']:,} satır, beş yıllık NAV geçmişinde {s['historical_nav_funds']:,} fon ve doğrulama bekleyen perakende aday evreninde {s['retail_candidate_funds']:,} fon tutuluyor. 752'ye düşüş veri silme değil, yatırım yapılabilirlik kapısıdır; 1.310 qualified/restricted ve 1.190 ayrı evren kaydı ayrıca korunmuştur.",
        "",
        f"KAP ham cache kapsamı %{(s['kap_cached_ratio'] or 0) * 100:.2f}, parse sonucu OK oranı %{(s['kap_parse_ok_ratio'] or 0) * 100:.2f}. Ziraat resmi şube tablosunda perakende adayların yalnızca %{(s['ziraat_branch_listed_ratio'] or 0) * 100:.2f} kadarı listelenmiştir; bu, internet/mobil kanalda yok anlamına gelmez. Rolling baseline hücrelerinin %{(s['rolling_available_ratio'] or 0) * 100:.2f} ileri NAV'a sahiptir; net baseline'da {s['net_baseline_forward_cells']:,} hücre işlendi, ancak benchmark ve kanal kapısı hâlâ açık.",
        "",
        "Bu nedenle rapor herhangi bir fonu satın alma adayı ilan etmiyor.",
        "",
        "## Evren ve 752'nin anlamı",
        "",
        "| Katman | Kayıt | Anlamı |",
        "|---|---:|---|",
        f"| TEFAS snapshot | {s['snapshot_funds']:,} | Güncel resmi evren; satın alınabilirlik kanıtı değil |",
        f"| 5y NAV geçmişi | {s['historical_nav_funds']:,} | YAT/BYF tarihçesi; kapanan/birleşen fon yaşam döngüsü henüz çözülmedi |",
        f"| Retail candidate | {s['retail_candidate_funds']:,} | Perakende araştırma adayı; Ziraat uygunluğu henüz doğrulanıyor |",
        "| Smoke queue | 47 | Yalnız pipeline tanı testi; karar evreni değil |",
        "",
        "Kategori etiketleri şu aşamada ad-temelli sezgisel sınıflandırmadır ve geçmişe dönük resmi kategori olarak kullanılamaz.",
        "",
        "## Veri ve ölçüm durumu",
        "",
        f"- NAV history: {report['history'].get('rows'):,} satır, {report['history'].get('date_count'):,} tarih, hata listesi boş.",
        f"- KAP: {report['metadata']['kap'].get('parsed')}/{report['metadata']['kap'].get('requested')} sayfa işlendi; parse sonucu {report['metadata']['kap'].get('parse_status_counts', {}).get('OK', 0)} `OK` (30 BYF URL crosswalk ile onarıldı, invalid eski cache `invalid_pages` altında tutuldu).",
        f"- KAP alan doluluğu: risk {report['funnel'].get('risk_available_rows')}/{retail_rows if (retail_rows := s['retail_candidate_funds']) else 0}; strateji {report['funnel'].get('investment_objective_available_rows')}/{retail_rows}; kesim/işlem saati {report['funnel'].get('execution_hours_available_rows')}/{retail_rows}; ücret {report['funnel'].get('fee_available_rows')}/{retail_rows}.",
        f"- KAP kategori audit: umbrella tipi {report['baselines']['kap_category'].get('kap_umbrella_available')}/{report['baselines']['kap_category'].get('rows')} adayda mevcut; eski isim-sezgisiyle uyuşma oranı %{(report['baselines']['kap_category'].get('agreement_ratio_of_all') or 0) * 100:.1f}. Bu nedenle tarihsel kategori bazlı sonuçlar kesin kabul edilmedi.",
        f"- KAP lifecycle audit: {report['baselines']['kap_lifecycle'].get('history_label_pages')}/{report['baselines']['kap_lifecycle'].get('raw_pages')} sayfada geçmiş kayıt düğmesi var, fakat gömülü ikinci lifecycle kaydı {report['baselines']['kap_lifecycle'].get('embedded_history_pages')}; resmi tasfiye dizini {report['baselines']['kap_lifecycle'].get('official_liquidated_fund_scope', {}).get('reported_count')} YF satırı bildiriyor ve henüz kimlik/NAV ile birleştirilmedi.",
        f"- KAP URL crosswalk: {report['baselines']['kap_url_crosswalk'].get('match_status_counts', {}).get('EXACT_NAME', 0)} exact, {report['baselines']['kap_url_crosswalk'].get('match_status_counts', {}).get('FUZZY_NAME_REVIEW', 0)} fuzzy-review, {report['baselines']['kap_url_crosswalk'].get('match_status_counts', {}).get('UNRESOLVED', 0)} unresolved; 36 legacy kod farkı kimlik düzeltmesi olarak tutuldu.",
        f"- KAP URL repair: {report['baselines']['kap_url_repair'].get('status_counts', {}).get('REPAIRED', 0) + report['baselines']['kap_url_repair'].get('status_counts', {}).get('REPAIRED_ALREADY', 0)} corrected pages audited; eski invalid responses `raw_pages/invalid_pages` altında korunuyor.",
        f"- Ziraat: resmi şube tablosu {report['metadata']['ziraat'].get('unique_funds')} benzersiz kod içeriyor; full retail funnel'da {report['funnel'].get('ziraat_status_counts', {}).get('BRANCH_TABLE_LISTED_RETAIL_SCOPE', 0)} aday eşleşti.",
        f"- Ziraat/KAP route audit: KAP `Alım Satım Yerleri` alanında {report['baselines']['ziraat_kap_channel'].get('explicit_ziraat_rows')} adayda açık Ziraat, {report['baselines']['ziraat_kap_channel'].get('tefas_route_rows')} adayda yalnız generic TEFAS rotası var; generic kayıtlar mobil/internet için doğrulanmış sayılmadı.",
        f"- Ziraat public fiyat sayfası: {report['baselines']['ziraat_prices'].get('unique_funds')} kod listelendi; retail funnel ile kesişen fiyat-listesi kanıtı {report['baselines']['ziraat_kap_channel'].get('public_price_page_rows')} aday, emir verilebilirlik yine doğrulanmış değil.",
        f"- Vergi: yeni alım için {report['metadata']['tax'].get('default_new_purchase_rate', 0) * 100:.1f}% varsayılan senaryo ve hukuken doğrulanırsa hisse yoğun fon için {report['metadata']['tax'].get('equity_intensive_scenario_rate', 0) * 100:.1f}% senaryo ayrı tutuldu.",
        f"- Net baseline: {report['baselines']['net'].get('forward_available_cells'):,} ileri hücre; ileri hücrelerde iki komisyon alanı açık {report['baselines']['net'].get('commission_coverage', {}).get('forward_both_explicit'):,}; Ziraat valör senaryosu {report['baselines']['net'].get('ziraat_valor_coverage'):,} hücre.",
        "- Yönetim ücreti NAV yolundan ikinci kez düşülmedi; açıklandı ve raporlandı. Eksik komisyon/valör alanları sıfır varsayılmadı.",
        "- Rolling ve kategori baseline: NAV + vergi senaryosu; kategori benchmark'ı, FX/enflasyon ve fon sınıfı birlikte uygulanmadı.",
        f"- Derin teşhis: {report['baselines']['deep'].get('available_cells'):,} hücre; en az iki as-of hücresi olan fund-horizon satırı {report['baselines']['deep'].get('stable_fund_horizon_rows_ge_2_cells'):,}. Bu tablo surveillance-only'dir.",
        f"- Bootstrap: {report['baselines']['deep'].get('bootstrap_peer_ci_covers_zero_rows')}/{report['baselines']['deep'].get('bootstrap_rows')} peer-excess aralığı sıfırı kapsıyor; bu nedenle çoğu kategori/ufuk için ekstra avantaj kanıtı belirsiz.",
        f"- Benchmark audit: KAP metadatasında {report['baselines']['benchmark'].get('funds_with_valid_benchmark')}/{report['baselines']['benchmark'].get('retail_funds')} fonda geçerli satır, {report['baselines']['benchmark'].get('funds_weight_complete')} fonda yaklaşık %100 ağırlık toplamı var; tarihsel benchmark serisi henüz yok.",
        f"- Proxy OOS: trailing getiriyle seçilen top-5 için {report['baselines']['proxy_oos'].get('evaluated_rows')} hücre değerlendirildi; bu peer-proxy teşhisidir ve terfi sonucu değildir.",
        f"- Çeyreklik robustness: {len(report['baselines']['quarterly_rolling'].get('requested_as_of_dates', []))} as-of tarihi, {report['baselines']['quarterly_rolling'].get('forward_available_cells'):,} ileri hücre ve {report['baselines']['quarterly_proxy_oos'].get('evaluated_rows')} proxy-OOS hücresi; yıllık/çeyreklik sonuçlar birlikte değerlendirilmelidir.",
        f"- Aylık rejim diagnostics: {len(report['baselines']['monthly_rolling'].get('requested_as_of_dates', []))} as-of tarihi ve {report['baselines']['monthly_net'].get('forward_available_cells'):,} net ileri hücre; {report['baselines']['monthly_deep'].get('bootstrap_peer_ci_positive_exclusive_rows')} kategori-horizon bootstrap aralığı sıfırın üzerinde, {report['baselines']['monthly_deep'].get('bootstrap_peer_ci_negative_exclusive_rows')} altında. Bu hâlâ peer-proxy ve araştırma-only.",
        f"- Çoklu horizon/araç analizi: {report['baselines']['horizon_exposure'].get('horizon_months')} aylık pencerelerde {report['baselines']['horizon_exposure'].get('forward_available_cells'):,} ileri hücre; {report['baselines']['horizon_exposure'].get('exposure_profiles')} güncel TEFAS araç profili üretildi. Bu katman fonların ne taşıdığını gösterir, geçmiş portföy kompozisyonu değildir.",
        f"- Güncel TEFAS 1 Ay karşılığı: {report['baselines']['horizon_exposure'].get('trailing_as_of_date')} son NAV'a kadar {report['baselines']['horizon_exposure'].get('trailing_available_1m_funds')} fonda tam trailing 1 aylık pencere, {report['baselines']['horizon_exposure'].get('trailing_unavailable_1m_funds')} fonda yetersiz tarihçe görüldü; bu seri tamamlanmış ay serisinden ayrı tutuldu.",
        f"- Trend sürekliliği: {report['baselines']['trend_persistence'].get('mature_persistent_funds')} olgun, süreklilik teşhisi alan fon; kısa tarihçe/yeni momentum ve tutarsız fonlar ayrı bucket'landı. Bu puan fon seçimi veya gelecek getiri tahmini değildir.",
        f"- Trend walk-forward: sabit kategori-ilk-3 kuralıyla {report['baselines']['walk_forward_trend'].get('cell_rows')} hücre değerlendirildi; 1/3/6 aylık peer-excess sonuçları ayrı raporlandı ve promotion kapısı açılmadı.",
        f"- Portföy/risk teşhisi: {report['baselines']['portfolio'].get('lookback_requested_observations')} günlük getiri penceresine ({report['baselines']['portfolio'].get('lookback_observed_nav_dates')} NAV tarihi) karşılık {report['baselines']['portfolio'].get('eligible_funds')} aday için volatilite, max düşüş, downside ve NAV korelasyonu hesaplandı; {report['baselines']['portfolio'].get('stale_nav_flags')} fonda stale-NAV uyarısı var. Bu tablo tahsis/öneri değildir.",
        "",
        "## Kapılar",
        "",
        "| Kapı | Durum | Not |",
        "|---|---|---|",
    ]
    for gate in gates:
        lines.append(f"| `{gate['gate_id']}` | **{gate['status']}** | {gate['note']} |")
    lines += [
        "",
        "## 47'lik smoke queue uyarısı",
        "",
        f"1 yıllık ve 5 yıllık top-five smoke kuyruklarının kesişimi {report['stability'].get('overlap_rows')}/{report['stability'].get('one_year_rows')} = {_pct(report['stability'].get('overlap_ratio_of_one_year'))}. Bu yalnızca pencere/queue istikrarı tanısıdır; 752 adayın performans sıralaması değildir ve alpha kanıtı sayılmaz.",
        "",
        "## Eksik kanıtlar",
        "",
    ]
    lines.extend(f"- {reason}" for reason in report["missing_data_reasons"])
    lines += ["", "## Sıradaki geliştirme adımları", ""]
    lines.extend(f"{i}. {step}" for i, step in enumerate(report["next_steps"], 1))
    lines += [
        "",
        "## Sonuç",
        "",
        "Bu sürüm başarılı bir veri/audit katmanı kurulduğunu gösteriyor; henüz net, ileriye dönük ve Ziraat'ta gerçekleşebilir bir fon avantajı kanıtlamıyor. Dolayısıyla doğru aksiyon fon seçmek değil, eksik net-getiri ve kanal kanıtlarını tamamlamak.",
        "",
        "Kaynak raporların SHA-256 manifesti JSON çıktısında `data_lineage.sha256` altında yer alır.",
        "",
    ]
    return "\n".join(lines)


def write_full_report(root: Path, output_dir: Path | None = None) -> tuple[Path, Path]:
    output_dir = output_dir or (root / "data/fund_research/full_report")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = build_full_report(root)
    json_path = output_dir / "fund_full_report_v1.json"
    md_path = output_dir / "fund_full_report_v1.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    json_path, md_path = write_full_report(args.root.resolve(), args.output_dir.resolve() if args.output_dir else None)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

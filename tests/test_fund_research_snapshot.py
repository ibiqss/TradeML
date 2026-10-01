from datetime import date
import json
import numpy as np

from analysis.fund_research.tefas_snapshot import (
    INFO_URL,
    build_payload,
    classify_name,
    request_plan,
    sha256_bytes,
    split_date_range,
)
from analysis.fund_research.investability_screen import screen_snapshot
from analysis.fund_research.kap_metadata import extract_kap_metadata, fund_url, parse_directory, parse_directory_entries, slugify
from analysis.fund_research.ziraat_channel import normalize_table
import pandas as pd
from analysis.fund_research.tax_rules import build_snapshot
from analysis.fund_research.horizon_stability import build_stability
from analysis.fund_research.master_panel import build_master_panel
from analysis.fund_research.rolling_baseline import compute_baseline
from analysis.fund_research.kap_cache_audit import audit_cache
from analysis.fund_research.category_baseline import summarize
from analysis.fund_research.net_baseline import _commissioned, _number, _term_lag
from analysis.fund_research.benchmark_audit import _as_rows, normalize_benchmark_label
from analysis.fund_research.deep_analysis import _bootstrap_summary
from analysis.fund_research.proxy_oos import build_proxy_oos
from analysis.fund_research.rolling_quarterly import quarterly_as_of_dates
from analysis.fund_research.portfolio_diagnostics import build_portfolio_diagnostics
from analysis.fund_research.kap_lifecycle_audit import (
    LIQUIDATED_YF_REPORTED_COUNT,
    _records,
    run_audit,
)
from analysis.fund_research.kap_url_crosswalk import build_crosswalk
from analysis.fund_research.ziraat_kap_channel_audit import classify_places
from analysis.fund_research.ziraat_prices_snapshot import normalize_table as normalize_prices_table
from analysis.fund_research.execution_subset_analysis import evidence_bucket
from analysis.fund_research.horizon_exposure_analysis import _after_tax, _latest_trailing_rows, _profile_rows


def test_payload_preserves_case_sensitive_tefas_keys():
    payload = build_payload(date(2026, 8, 7), date(2026, 8, 7), "YAT")
    assert payload["sfonTurKod"] is None
    assert payload["sFonTurKod"] == ""
    assert payload["basTarih"] == "20260807"
    assert payload["bitTarih"] == "20260807"


def test_date_range_is_inclusive_and_chunked():
    chunks = split_date_range(date(2026, 1, 1), date(2026, 2, 1), max_days=10)
    assert chunks[0] == (date(2026, 1, 1), date(2026, 1, 10))
    assert chunks[-1] == (date(2026, 1, 31), date(2026, 2, 1))
    assert chunks[1][0].toordinal() == chunks[0][1].toordinal() + 1


def test_request_plan_is_deterministic_and_separates_breakdown():
    plans = request_plan(date(2026, 8, 7), ("YAT", "BYF"), include_breakdown=True)
    assert len(plans) == 4
    assert plans[0].url == INFO_URL
    assert plans[1].columns == "breakdown"
    assert plans[2].kind == "BYF"


def test_name_heuristic_is_explicit_and_conservative():
    assert classify_name("Ziraat Portföy Para Piyasası (TL) Fonu") == (
        "money_market",
        "name_heuristic_v1",
    )
    assert classify_name("Yeni Deneysel Fon") == ("unclassified", "name_heuristic_v1")
    assert classify_name("Özel Sektör Borçlanma Araçları Fonu") == ("debt", "name_heuristic_v1")
    assert classify_name("Yabancı Borçlanma Araçları Fonu") == ("eurobond_foreign_debt", "name_heuristic_v1")


def test_sha256_is_stable():
    assert sha256_bytes(b"fund") == sha256_bytes(b"fund")
    assert sha256_bytes(b"fund") != sha256_bytes(b"Fund")


def test_kap_slug_is_deterministic():
    assert slugify("ATA PORTFÖY PARA PİYASASI (TL) FONU") == "ata-portfoy-para-piyasasi-tl-fonu"
    assert fund_url("AAL", "ATA PORTFÖY PARA PİYASASI (TL) FONU").endswith(
        "/aal-ata-portfoy-para-piyasasi-tl-fonu"
    )


def test_kap_directory_prefers_exact_general_url():
    raw = '<a href="/tr/fon-bilgileri/ozet/bbf-pardus-portfoy"><span class="x">BBF</span></a>'
    assert parse_directory(raw)["BBF"].endswith("/tr/fon-bilgileri/genel/bbf-pardus-portfoy")


def test_kap_directory_entries_supports_name_crosswalk_for_legacy_byf_code():
    raw = '<a href="/tr/fon-bilgileri/ozet/zpx30-ziraat-bist"><span>ZPX30</span></a><a href="/tr/fon-bilgileri/ozet/zpx30-ziraat-bist">ZİRAAT BIST FONU</a>'
    entries = parse_directory_entries(raw)
    assert entries == [{
        "kap_code": "ZPX30",
        "fund_name": "ZİRAAT BIST FONU",
        "summary_url": "https://www.kap.org.tr/tr/fon-bilgileri/ozet/zpx30-ziraat-bist",
        "general_url": "https://www.kap.org.tr/tr/fon-bilgileri/genel/zpx30-ziraat-bist",
    }]


def test_kap_metadata_parser_preserves_missing_fields():
    html = r'''{"fundDetail":[{"itemName":"Temel Alım Satım Bilgileri","value":[{"alimSatimSaatleri":"09:00 - 13:30","alimSatimYerleri":"TEFAS","alinabilecekAsgariPayAdedi":"1"}],"disclosureIndex":null},{"itemName":"Fon Yönetim Ücreti Oranı ve Giriş-Çıkış Komisyonları","value":[{"uygulananYonetimUcretiOranYillikYuzde":"1,20"}],"disclosureIndex":null},{"itemName":"Fonun Yatırım Stratejisi ve Risk Değeri","value":[{"riskDegeri":"4","fonunYatirimAmaci":"test"}],"disclosureIndex":null}],"lang":"tr"}'''
    result = extract_kap_metadata(html, code="AAA", name="Test Fon", url="https://kap.org.tr/x", retrieved_at="now", raw_sha256="hash")
    assert result["risk_value"] == "4"
    assert result["buy_sell_hours"] == "09:00 - 13:30"
    assert result["management_fee_annual_pct"] == "1,20"
    assert result["entry_commission_pct"] is None


def test_kap_metadata_prefers_stable_item_key_over_mojibake_item_name():
    html = r'''{"fundDetail":[{"itemName":"Fonun Bağlı Olduğu Şemsiye Fonun Türü","itemKey":"kpy81_acc1_fon_sem_tur","value":"Para Piyasası Şemsiye Fonu","disclosureIndex":null},{"itemName":"Fonun Yatýrým Stratejisi ve Risk Deðeri","itemKey":"kpy81_acc1_amac_strateji","value":[{"fonunYatirimAmaci":"Açık strateji metni","riskDegeri":"5"}],"disclosureIndex":null}]}'''
    result = extract_kap_metadata(html, code="AAA", name="Test Fon", url="https://kap.org.tr/x", retrieved_at="now", raw_sha256="hash")
    assert result["investment_objective"] == "Açık strateji metni"
    assert result["risk_value"] == "5"
    assert result["fund_umbrella_type"] == "Para Piyasası Şemsiye Fonu"


def test_kap_lifecycle_audit_does_not_treat_history_button_as_history(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    html = r'''<script>historyButtonMessage="Geçmiş kayıtları gör";{"itemKey\":\"kpy81_acc1_fon_sem_tur\",\"value\":\"Hisse Şemsiye Fonu\",\"disclosureIndex\":null,\"creationDate\":\"01/01/2025 10:00:00\"}</script>'''
    (raw_dir / "AAA.html").write_text(html, encoding="utf-8")
    rows = _records(html)
    assert len(rows) == 1
    frame, report = run_audit(raw_dir)
    assert report["history_label_pages"] == 1
    assert report["embedded_history_pages"] == 0
    assert frame.iloc[0]["status"] == "CURRENT_PAGE_ONLY_HISTORY_NOT_EMBEDDED"


def test_kap_lifecycle_report_keeps_official_liquidated_scope_explicit(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "AAA.html").write_text("historyButtonMessage", encoding="utf-8")
    _, report = run_audit(raw_dir)
    scope = report["official_liquidated_fund_scope"]
    assert scope["reported_count"] == LIQUIDATED_YF_REPORTED_COUNT == 755
    assert scope["status"] == "OFFICIAL_SCOPE_OBSERVED_NOT_JOINED"
    assert report["survivorship_gate"] == "REVIEW_REQUIRED_UNTIL_LIQUIDATED_JOIN"


def test_kap_url_crosswalk_resolves_legacy_code_by_exact_name(tmp_path):
    queue = pd.DataFrame([{"fund_code": "ZBB", "fund_name": "ZİRAAT BIST 30 FONU"}])
    directory = '<a href="/tr/fon-bilgileri/ozet/zpx30-ziraat-bist"><span>ZPX30</span></a><a href="/tr/fon-bilgileri/ozet/zpx30-ziraat-bist">ZİRAAT BIST 30 FONU</a>'
    queue_path, directory_path = tmp_path / "queue.parquet", tmp_path / "directory.html"
    queue.to_parquet(queue_path, index=False)
    directory_path.write_text(directory, encoding="utf-8")
    frame, report = build_crosswalk(queue_path, directory_path)
    assert report["match_status_counts"]["EXACT_NAME"] == 1
    assert frame.iloc[0]["kap_fund_code"] == "ZPX30"


def test_ziraat_kap_channel_audit_separates_explicit_and_generic_tefas_routes():
    assert classify_places("T.C. Ziraat Bankası A.Ş. Şubeleri ve TEFAS") == "KAP_EXPLICIT_ZIRAAT_AND_TEFAS"
    assert classify_places("Kurucu ve TEFAS üyesi fon dağıtım kuruluşları") == "KAP_TEFAS_ROUTE_PLAUSIBLE_UNVERIFIED"
    assert classify_places("Kurucu şirket") == "KAP_NAMED_DISTRIBUTOR_OR_FOUNDER_ONLY"
    assert classify_places(None) == "PLACES_MISSING"


def test_ziraat_prices_snapshot_keeps_public_listing_separate_from_execution():
    table = pd.DataFrame(
        [["2003", "TZV", "Örnek Fon", "TRY", "1,23", "1,24", "%1,00"]],
        columns=["Banka Fon Kodu", "Takasbank Kodu", "Fon Adı", "Döviz Kodu", "Fiyat", "Fiyat.1", "Değişim Oranı"],
    )
    out = normalize_prices_table(table, as_of_date="2026-08-09", source_url="x", source_sha256="h")
    assert out.iloc[0]["tefas_fund_code"] == "TZV"
    assert bool(out.iloc[0]["public_price_page_listed"])
    assert out.iloc[0]["channel_scope"] == "ziraat_public_prices_page"


def test_horizon_exposure_profile_keeps_instrument_mix_and_missing_scope():
    screen = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "category_heuristic": "equity", "universe_bucket": "retail_candidate_unverified"},
            {"kind": "BYF", "fund_code": "BBB", "fund_name": "B", "category_heuristic": "foreign_equity", "universe_bucket": "retail_candidate_unverified"},
        ]
    )
    breakdown = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "date": "2026-08-07", "stock_pct": 70.0, "repo_pct": 30.0},
        ]
    )
    out = _profile_rows(screen, breakdown)
    assert out.loc[out.fund_code.eq("AAA"), "top_instrument"].item() == "stock_pct"
    assert out.loc[out.fund_code.eq("AAA"), "exposure_sum_pct"].item() == 100.0
    assert bool(out.loc[out.fund_code.eq("BBB"), "breakdown_missing"].item())
    assert _after_tax(0.10) == 0.0825


def test_latest_trailing_window_rejects_partial_history_and_uses_latest_nav():
    history = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "date": "2026-07-07", "price": 100.0},
            {"kind": "YAT", "fund_code": "AAA", "date": "2026-08-07", "price": 110.0},
            {"kind": "YAT", "fund_code": "BBB", "date": "2026-07-20", "price": 100.0},
            {"kind": "YAT", "fund_code": "BBB", "date": "2026-08-07", "price": 105.0},
        ]
    )
    panel = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "category_heuristic": "equity"},
            {"kind": "YAT", "fund_code": "BBB", "fund_name": "B", "category_heuristic": "equity"},
        ]
    )
    out = _latest_trailing_rows(history, panel, horizon_months=(1,))
    assert out.loc[out.fund_code.eq("AAA"), "cell_status"].item() == "TRAILING_AVAILABLE"
    assert np.isclose(out.loc[out.fund_code.eq("AAA"), "forward_return_gross_nav"].item(), 0.10)
    assert out.loc[out.fund_code.eq("BBB"), "cell_status"].item() == "TRAILING_NOT_AVAILABLE"


def test_ziraat_channel_normalization_keeps_direction_and_qualified_marker():
    table = pd.DataFrame(
        [["1", "ABC", "Örnek Serbest Fon*", "13:30'dan Önce", "(T+1) Günü", "(T+1) Fiyatı"]],
        columns=[
            "Banka Fon Kodu",
            "Takasbank Borsa Kodu",
            "Fon",
            "Talep Saati  (T Günü)",
            "Talebin Gerçekleşme Günü",
            "Talebin Gerçekleşme Fiyatı",
        ],
    )
    out = normalize_table(table, direction="buy", as_of_date="2026-08-08", source_sha256="x")
    assert out.loc[0, "direction"] == "buy"
    assert out.loc[0, "tefas_fund_code"] == "ABC"
    assert bool(out.loc[0, "qualified_only_marker"])
    assert out.loc[0, "fund_name"] == "Örnek Serbest Fon"


def test_tax_snapshot_is_scenario_only(tmp_path):
    report = build_snapshot(tmp_path / "tax.json", as_of=date(2026, 8, 8))
    assert report["default_new_purchase_rate"] == 0.175
    assert report["equity_intensive_scenario_rate"] == 0.0
    assert report["promotion_allowed"] is False


def test_horizon_stability_marks_non_overlapping_candidates(tmp_path):
    one = pd.DataFrame(
        [{"fund_code": "AAA", "category_heuristic": "equity", "fund_name": "A", "total_return_gross_nav": 0.1, "annualized_return_gross_nav": 0.1, "max_drawdown": -0.1, "sortino_preliminary": 1.0}]
    )
    five = pd.DataFrame(
        [{"fund_code": "BBB", "category_heuristic": "equity", "fund_name": "B", "total_return_gross_nav": 1.0, "annualized_return_gross_nav": 0.2, "max_drawdown": -0.2, "sortino_preliminary": 1.2}]
    )
    one_path, five_path = tmp_path / "one.parquet", tmp_path / "five.parquet"
    one.to_parquet(one_path, index=False)
    five.to_parquet(five_path, index=False)
    report = build_stability(one_path, five_path, tmp_path / "out")
    assert report["overlap_rows"] == 0
    out = pd.read_parquet(tmp_path / "out" / "fund_horizon_stability_v1.parquet")
    assert set(out["candidate_stability"]) == {"ONE_YEAR_ONLY", "FIVE_YEAR_ONLY"}


def test_master_panel_retains_full_history_and_retail_scope(tmp_path):
    metrics = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "observations": 252, "invalid_price_rows": 0, "first_date": "2025-01-01", "last_date": "2026-01-01", "coverage_ratio": 1.0, "universe_bucket": "retail_candidate_unverified", "category_heuristic": "equity"},
            {"kind": "YAT", "fund_code": "BBB", "fund_name": "B", "observations": 10, "invalid_price_rows": 0, "first_date": "2026-01-01", "last_date": "2026-01-10", "coverage_ratio": 0.01, "universe_bucket": "FULL_HISTORY", "category_heuristic": "debt"},
        ]
    )
    screen = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "category_heuristic": "equity", "universe_bucket": "retail_candidate_unverified"},
            {"kind": "YAT", "fund_code": "BBB", "fund_name": "B", "category_heuristic": "debt", "universe_bucket": "qualified_or_restricted_candidate"},
        ]
    )
    metrics_path, screen_path = tmp_path / "metrics.parquet", tmp_path / "screen.parquet"
    metrics.to_parquet(metrics_path, index=False)
    screen.to_parquet(screen_path, index=False)
    report = build_master_panel(metrics_path, screen_path, tmp_path / "panel")
    assert report["rows"] == 2
    assert report["retail_rows"] == 1
    out = pd.read_parquet(tmp_path / "panel" / "fund_retail_panel_v1.parquet")
    assert out.iloc[0]["horizon_1y_status"] == "AVAILABLE"


def test_rolling_baseline_keeps_unavailable_forward_cells(tmp_path):
    history = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "date": f"2026-01-{day:02d}", "price": float(day)}
            for day in range(1, 11)
        ]
    )
    panel = pd.DataFrame(
        [{"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "panel_scope": "RETAIL_CANDIDATE_UNVERIFIED", "category_heuristic": "equity"}]
    )
    hp, pp = tmp_path / "history.parquet", tmp_path / "panel.parquet"
    history.to_parquet(hp, index=False)
    panel.to_parquet(pp, index=False)
    report = compute_baseline(hp, pp, tmp_path / "out", as_of_dates=["2026-01-10"])
    assert report["rows"] == 3
    out = pd.read_parquet(tmp_path / "out" / "fund_rolling_baseline_v1.parquet")
    assert set(out["cell_status"]) == {"FORWARD_NOT_AVAILABLE"}
    assert set(out["tax_default_rate"]) == {0.175}


def test_kap_cache_audit_reports_missing_without_excluding(tmp_path):
    queue = pd.DataFrame([{"fund_code": "AAA"}, {"fund_code": "BBB"}])
    queue_path = tmp_path / "queue.parquet"
    queue.to_parquet(queue_path, index=False)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "AAA.html").write_text("raw", encoding="utf-8")
    report = audit_cache(queue_path, raw_dir, tmp_path / "audit.json")
    assert report["cached_funds"] == 1
    assert report["missing_codes"] == ["BBB"]


def test_category_baseline_only_uses_forward_available_cells(tmp_path):
    baseline = pd.DataFrame(
        [
            {"fund_code": "AAA", "category_heuristic": "equity", "horizon": "1m", "cell_status": "FORWARD_AVAILABLE", "requested_as_of_date": "2025-01-01", "forward_return_gross_nav": 0.1, "forward_return_after_default_tax": 0.09, "forward_return_after_equity_tax_scenario": 0.1},
            {"fund_code": "BBB", "category_heuristic": "equity", "horizon": "1m", "cell_status": "FORWARD_NOT_AVAILABLE", "requested_as_of_date": "2025-01-01", "forward_return_gross_nav": None, "forward_return_after_default_tax": None, "forward_return_after_equity_tax_scenario": None},
        ]
    )
    path = tmp_path / "baseline.parquet"
    baseline.to_parquet(path, index=False)
    report = summarize(path, tmp_path / "out")
    assert report["available_cells"] == 1
    out = pd.read_parquet(tmp_path / "out" / "fund_category_baseline_v1.parquet")
    assert out.iloc[0]["cells"] == 1


def test_net_baseline_parses_numeric_and_valor_terms_without_tenfold_lag():
    assert _number(2.0) == 2.0
    assert _number("2,50") == 2.5
    assert _term_lag("13:30'dan Önce | (T+1) Günü | (T+1) Fiyatı") == 1
    assert _term_lag("13:30'dan Sonra | (T+3) Günü | (T+2) Fiyatı") == 3


def test_net_baseline_commission_is_separate_from_nav_fee_metadata():
    # 10% NAV gain with 1% entry and 2% exit, then 17.5% tax on the gain.
    result = _commissioned(0.10, 1.0, 2.0, 0.175)
    assert round(result, 8) == round(((0.99 * 1.10 * 0.98 - 1.0) * (1 - 0.175)), 8)


def test_benchmark_audit_normalizes_labels_and_arrays():
    raw = np.array([{"karsilastirmaOlcutu": "BİST-KYD Repo (Brüt) Endeksi", "karsilastirmaOlcutununOrani": "100"}], dtype=object)
    rows = _as_rows(raw)
    assert len(rows) == 1
    assert normalize_benchmark_label(rows[0]["karsilastirmaOlcutu"]) == "BIST-KYD REPO (BRUT) ENDEKSI"


def test_execution_evidence_bucket_prioritizes_strongest_public_evidence():
    assert evidence_bucket({
        "ziraat_channel_evidence": "PUBLIC_PRICE_AND_KAP_EXPLICIT_ZIRAAT",
        "public_price_page_listed": True,
        "branch_table_listed": True,
    }) == "PUBLIC_PRICE_AND_KAP_EXPLICIT_ZIRAAT"
    assert evidence_bucket({
        "ziraat_channel_evidence": "TEFAS_ROUTE_UNVERIFIED",
        "public_price_page_listed": True,
        "branch_table_listed": False,
    }) == "PUBLIC_PRICE_PAGE_LISTED"
    assert evidence_bucket({
        "ziraat_channel_evidence": "TEFAS_ROUTE_UNVERIFIED",
        "public_price_page_listed": False,
        "branch_table_listed": False,
    }) == "TEFAS_ROUTE_UNVERIFIED"


def test_deep_bootstrap_is_deterministic_and_keeps_peer_uncertainty():
    frame = pd.DataFrame(
        [
            {"category_heuristic": "equity", "horizon": "1m", "forward_after_default_tax": 0.10, "peer_excess_after_default_tax": 0.01},
            {"category_heuristic": "equity", "horizon": "1m", "forward_after_default_tax": -0.02, "peer_excess_after_default_tax": -0.01},
        ]
    )
    first = _bootstrap_summary(frame, repetitions=50, seed=7)
    second = _bootstrap_summary(frame, repetitions=50, seed=7)
    assert first.equals(second)
    assert bool(first.iloc[0]["ci_covers_zero_peer"])


def test_proxy_oos_selects_only_trailing_signal(tmp_path):
    codes = ["A", "B", "C", "D", "E"]
    net = pd.DataFrame(
        [
            {
                "kind": "YAT",
                "fund_code": code,
                "fund_name": code,
                "category_heuristic": "equity",
                "requested_as_of_date": "2025-01-01",
                "horizon": "1m",
                "cell_status": "FORWARD_AVAILABLE",
                "forward_after_default_tax": 0.10 - index * 0.01,
            }
            for index, code in enumerate(codes)
        ]
    )
    rolling = pd.DataFrame(
        [
            {
                "kind": "YAT",
                "fund_code": code,
                "requested_as_of_date": "2025-01-01",
                "horizon": "1m",
                "trailing_return_gross_nav": float(index),
            }
            for index, code in enumerate(codes)
        ]
    )
    net_path, rolling_path = tmp_path / "net.parquet", tmp_path / "rolling.parquet"
    net.to_parquet(net_path, index=False)
    rolling.to_parquet(rolling_path, index=False)
    report = build_proxy_oos(net_path, rolling_path, tmp_path / "out")
    assert report["evaluated_rows"] == 1
    assert report["evaluated_rows_detail"][0]["selected_codes"] == ["E", "D", "C", "B", "A"]


def test_quarterly_schedule_does_not_request_future_quarter_end(tmp_path):
    history_path = tmp_path / "history.parquet"
    pd.DataFrame({"date": ["2025-01-02", "2025-08-07"], "price": [1.0, 1.1]}).to_parquet(history_path, index=False)
    dates = quarterly_as_of_dates(history_path)
    assert dates[-1] == "2025-06-30"


def test_portfolio_diagnostics_keeps_missing_navs_and_flags_stale_returns(tmp_path):
    dates = pd.bdate_range("2025-01-01", periods=220)
    history = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "date": day, "price": 1.0 + index / 220}
            for index, day in enumerate(dates)
        ]
        + [
            {"kind": "YAT", "fund_code": "BBB", "fund_name": "B", "date": day, "price": 1.0}
            for day in dates
        ]
    )
    funnel = pd.DataFrame(
        [
            {"kind": "YAT", "fund_code": "AAA", "fund_name": "A", "category_heuristic": "equity", "channel_eligibility": "UNVERIFIED_ZIRAAT", "security_id": "YAT:AAA", "risk_min": 4, "risk_max": 6, "fee_annual_numeric": 2.0},
            {"kind": "YAT", "fund_code": "BBB", "fund_name": "B", "category_heuristic": "debt", "channel_eligibility": "UNVERIFIED_ZIRAAT", "security_id": "YAT:BBB", "risk_min": 2, "risk_max": 3, "fee_annual_numeric": 1.0},
        ]
    )
    history_path, funnel_path = tmp_path / "history.parquet", tmp_path / "funnel.parquet"
    history.to_parquet(history_path, index=False)
    funnel.to_parquet(funnel_path, index=False)
    report = build_portfolio_diagnostics(history_path, funnel_path, tmp_path / "out", lookback_days=200, min_observations=180)
    assert report["eligible_funds"] == 2
    assert report["stale_nav_flags"] == 1
    out = pd.read_parquet(tmp_path / "out" / "fund_portfolio_metrics_v1.parquet")
    assert bool(out.loc[out["fund_code"].eq("BBB"), "stale_nav_flag"].iloc[0])

# TradeBOTU — çalışma rehberi

## Zorunlu araştırma güncellemesi — 2026-09-05

Strateji çalışmasından önce [tek araştırma protokolünü](docs/RESEARCH_PROTOCOL.md)
ve [AGENTS.md](AGENTS.md) okuyun. Eski beşli kabul geçersizdir. Kayıtlı plan,
kanıta bağlı JSON rapor ve Markdown sonuç özeti olmadan yeni shadow paketi yoktur.
Alttaki tarihsel akış notları bu protokolün yerini alamaz; runtime durumunu güncel
registry/config dosyalarından doğrulayın, eski metinden aktif/kapalı varsaymayın.

## Proje durumu

TradeBOTU, SOL/ETH/BTC için kapalı mum, next-open backtest ve shadow gözlem
pipeline'ıdır. Aktif araştırma 1H ve 5M bundle'larıyla sınırlıdır; eski GA,
combo ve 15M kripto workbench'leri arşivdedir.

Şu an `config/pipeline_freeze.json` aktif olduğu için yeni shadow sinyali ve
gerçek emir üretilemez. Bu freeze kaldırılmadan strateji promote edilmez.

## Kaynak-gerçeklik sırası

```text
ResearchRun (analysis/runs/<run_id>/)
  → artifact_manifest.json
  → validation_snapshot.json
  → shadow_bundle.json
  → shadow runtime (logs/runtime/<runtime_id>/)
  → parity/read-only dashboard
```

`analysis/reports/` insan-okur export ve legacy evidence alanıdır; yeni
araştırma çıktısı üzerine yazılmaz. `analysis/generated/` geçici scratch alanı,
`archive/` ise frozen kanıttır.

## Kanonik kod alanları

- `data/` — tarihsel OHLCV, futures context ve microstructure girdileri
- `analysis/strategy_factory/` — fikir, blueprint, workbench ve adapter'lar
- `tools/research_core.py` — CROWD/K2C4 araştırmalarının tek çekirdeği (dönemler, gerçek ücret profilleri, istatistik, rastgele giriş
  karşılaştırması, CROWD-F1 / K2C4 / TREND_LONG bacakları, portföy katkısı). Yeni çalışmalar bunu kullanır; kopyalamaz.
  Testleri `tests/test_research_core.py` ve `tests/test_money_path_causality.py`.
- `analysis/optimized_backtest.py`, `analysis/scoring.py` — backtest contract
- `analysis/backtest_data_audit.py`, `analysis/evidence_ledger.py` — kanıt/audit
- `live_trading/` — runtime; research çıktısı bu alana dosya yazmaz
- `dashboard_web/` — read-only normalized read model
- `deploy/` — preflight, başlatma/durdurma ve reconciliation
- `tests/` — contract, integration ve safety testleri

## Değişiklik kuralları

1. Fikir önce tam blueprint olmalıdır: mekanizma, setup, trigger, confirmation,
   invalidation, exit, risk ve validation gates.
2. Research run immutable manifest/hash üretmeden shadow bundle oluşturulmaz.
3. Backtest ve shadow aynı execution profile kullanır; horizon, maliyet ve PnL
   birimleri farklıysa sonuç `NON_COMPARABLE` olarak işaretlenir.
4. Dashboard backtest çalıştırmaz, promote/deploy etmez ve emir açmaz.
5. JSON/JSONL/parquet export'ları silinmez; runtime'ın durable state'i SQLite
   ve açıkça tanımlı runtime evidence alanıdır.
6. `.env` ve anahtarlar commit edilmez.

## Faydalı komutlar

```powershell
python tools/verify_layout.py
pwsh -File scripts/run_test_matrix.ps1 -Suite smoke
pwsh -File scripts/run_test_matrix.ps1 -Suite research
pwsh -File scripts/clean_workspace.ps1
python deploy/shadow_preflight_check.py
```

Güncel raporlar [`analysis/reports/INDEX.md`](analysis/reports/INDEX.md), test
matrisi [`tests/TEST_MATRIX.md`](tests/TEST_MATRIX.md) ve yapı sözleşmesi
[`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) içindedir.

# TradeBOTU — çalışma rehberi

## Zorunlu araştırma güncellemesi — 2026-09-05

Strateji çalışmasından önce [tek araştırma protokolünü](docs/RESEARCH_PROTOCOL.md)
ve [AGENTS.md](AGENTS.md) okuyun. Eski beşli kabul geçersizdir. Kayıtlı plan,
kanıta bağlı JSON rapor ve Markdown sonuç özeti olmadan yeni shadow paketi yoktur.
Alttaki tarihsel akış notları bu protokolün yerini alamaz; runtime durumunu güncel
registry/config dosyalarından doğrulayın, eski metinden aktif/kapalı varsaymayın.

## Proje durumu (2026-10-23)

Çalışan sistem sunucuda: CROWD (BTC/ETH/SOL; Binance global L/S oranına karşıt), K2C4 ve TREND_LONG paper kaydı,
CROWD canlı yürütücüsü kuru modda (gerçek emir yok). `config/pipeline_freeze.json` aktif: canlı mod freeze kaldırılmadan
ve operatör onayı olmadan açılmaz. Eski GA / combo / 15M workbench'leri ve eski shadow üçlüsü arşivdedir.

## Üretim yolu (2026-10-23 kararı)

```text
Araştırma : PLAN (sonuçlardan önce commit) → tools/<çalışma>.py (tools/research_core.py ile)
            → analysis/reports/<çalışma>/RESULTS_*.md + ham JSON → karar KABUL / PAPER-İZLEME / RED
            (docs/RESEARCH_PROTOCOL.md, 2026-10-23 bölümü)
Paper     : tools/crowd_paper*.py, tools/k2c4_paper.py → deploy/install_crowd_paper.ps1 → sunucu /var/lib/tradebot/crowd_paper
Canlı     : tools/crowd_live.py (paper kararlarını okur) → deploy/install_crowd_live.ps1 → /var/lib/tradebot/crowd_live
Kontrol   : tools/live_vs_paper.py (paper ↔ canlı), tools/k2c4_features_parity.py (paper ↔ araştırma)
Kayıt     : her kurulum deploy/deployments.jsonl'a git commit + sunucu sha256 eşleşmesini yazar; eşleşmezse kurulum hata verir
Yedek     : günlük sunucu görüntüsü (tradebot-state-backup), bilgisayara deploy/pull_state_backup.ps1
Uyarı     : paper / canlı / xex / yedek birimleri çökerse tradebot-unit-alert@ Telegram'a yazar
```

Eski ResearchRun → artifact_manifest → shadow_bundle zinciri (`analysis/runs/`) emekli stratejiler için kurulmuştu; arşivdir,
yeni iş onu kullanmaz. Denetim kaydı: `analysis/reports/audit_20261019/`.

`analysis/reports/` araştırma çıktısı ve kanıt alanıdır; eski çalışmaların dosyaları üzerine yazılmaz.
`analysis/generated/` geçici scratch alanı, `archive/` ise frozen kanıttır.

## Kanonik kod alanları

- `data/` — tarihsel OHLCV, futures context ve microstructure girdileri
- `analysis/strategy_factory/` — fikir, blueprint, workbench ve adapter'lar
- `tools/research_core.py` — CROWD/K2C4 araştırmalarının tek çekirdeği (dönemler, gerçek ücret profilleri, istatistik, rastgele giriş
  karşılaştırması, CROWD-F1 / K2C4 / TREND_LONG bacakları, portföy katkısı). Yeni çalışmalar bunu kullanır; kopyalamaz.
  Testleri `tests/test_research_core.py` ve `tests/test_money_path_causality.py`.
- `tools/research_eval.py` + `tools/candidates.py` — her yeni aday için tek değerlendirme kapısı ve deneme defteri
  (`analysis/reports/trial_ledger.jsonl`); kullanım `docs/RESEARCH_PROTOCOL.md`, 2026-11-09 bölümü.
- `analysis/optimized_backtest.py`, `analysis/scoring.py` — backtest contract
- `analysis/backtest_data_audit.py`, `analysis/evidence_ledger.py` — kanıt/audit
- `live_trading/` — runtime; research çıktısı bu alana dosya yazmaz
- `dashboard_web/` — read-only normalized read model
- `deploy/` — preflight, başlatma/durdurma ve reconciliation
- `tests/` — contract, integration ve safety testleri

## Değişiklik kuralları

1. Fikir önce tam blueprint olmalıdır: mekanizma, setup, trigger, confirmation,
   invalidation, exit, risk ve validation gates.
2. Paper / canlıya giden kod `run_test_matrix.ps1 -Suite production` takımından geçer ve yalnız `deploy/install_*.ps1`
   ile dağıtılır (deployments.jsonl kaydı). Sunucu değişikliği kullanıcı onayı ister.
3. Backtest ve shadow aynı execution profile kullanır; horizon, maliyet ve PnL
   birimleri farklıysa sonuç `NON_COMPARABLE` olarak işaretlenir.
4. Dashboard backtest çalıştırmaz, promote/deploy etmez ve emir açmaz.
5. JSON/JSONL/parquet export'ları silinmez; runtime'ın durable state'i SQLite
   ve açıkça tanımlı runtime evidence alanıdır.
6. `.env` ve anahtarlar commit edilmez.

## Faydalı komutlar

```powershell
pwsh -File scripts/run_test_matrix.ps1 -Suite production
pwsh -File deploy/pull_state_backup.ps1
python tools/verify_layout.py
pwsh -File scripts/run_test_matrix.ps1 -Suite smoke
pwsh -File scripts/run_test_matrix.ps1 -Suite research
pwsh -File scripts/clean_workspace.ps1
python deploy/shadow_preflight_check.py
```

Güncel raporlar [`analysis/reports/INDEX.md`](analysis/reports/INDEX.md), test
matrisi [`tests/TEST_MATRIX.md`](tests/TEST_MATRIX.md) ve yapı sözleşmesi
[`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) içindedir.

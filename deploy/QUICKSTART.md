# TradeBOTU — Yerel shadow quickstart

Bu dosya eski Oracle/tmux deploy talimatlarının yerine geçer. Eski WAE/ADX
parametreleri ve getiri rakamları artık aktif pipeline'ı temsil etmez; sunucu
adresi veya SSH anahtarı bu repoda tutulmaz.

## Güvenli varsayılanlar

- `config/pipeline_freeze.json` shadow gözlemini açık, gerçek emirleri kapalı
  tutan güvenlik sınırıdır. Sadece açık gözlem durumu ve başarılı preflight ile
  worker başlatılır; dosya eksikse veya tekrar freeze edilirse fail-closed olur.
- Gerçek emirler kapalıdır; dashboard read-only'dir.
- Eski shadow state/ledger/replay dosyaları silinmez ve yeni ölçümlere
  otomatik olarak karıştırılmaz.
- Bundle yüklemesi bundle_hash, artifact manifest ve immutable artifact
  SHA-256 kayıtlarını doğrular; doğrulama yoksa başlatılmaz.
- Bundle ancak kendi `bundle_hash`, artifact manifest ve immutable artifact
  SHA-256 kayıtları birlikte doğrulanırsa başlatılabilir.

## Kontrol ve başlatma

Repository kökünden çalıştırın:

```powershell
python deploy/shadow_preflight_check.py
```

Bu komut freeze ve bundle sözleşmesini kontrol eder. `UNFROZEN_FOR_SHADOW_OBSERVATION`
durumu olmadan gerçek shadow başlatılmaz. Acceptance sonrasında immutable bir bundle ile:

```powershell
pwsh -File deploy/start_shadow_bundle.ps1 `
  -BundlePath analysis/runs/<run_id>/shadow_bundle.json
```

Desteklenen operasyon komutları `deploy/README.md` ve `scripts/README.md`
içinde listelenir; dashboard process başlatmaz, deploy etmez ve emir açmaz.

## Durdurma ve uzlaştırma

```powershell
pwsh -File deploy/stop_shadow_paper.ps1
python deploy/reconcile_runtime.py --help
```

Kapatmadan önce `logs/runtime/<runtime_id>/` altındaki SQLite/state/ledger
kanıtlarını koruyun. Açık eski paper pozisyonları silinmez; pause/recovery
raporunda `OPEN_AT_PAUSE` veya `RECONCILIATION_REQUIRED` olarak kalır.

## Dashboard ve raporlar

```powershell
python dashboard_web/main.py
```

Güncel okunabilir raporların tek listesi:

- [`analysis/reports/INDEX.md`](../analysis/reports/INDEX.md)
- [`tests/TEST_MATRIX.md`](../tests/TEST_MATRIX.md)
- [`docs/WORKTREE_CLEANUP_20260815.md`](../docs/WORKTREE_CLEANUP_20260815.md)

## Sunucuya taşıma notu

Sunucu dağıtımı için `deploy/deploy.py` staged release kullanır; mevcut bot
staging doğrulanmadan durdurulmaz ve başarısız health check'te rollback yapılır.
Auth/reverse-proxy ve ayrı operator token katmanı kurulmadan `--live`
çalıştırmayın.

# TradeBOTU — proje kuralları

## Zorunlu araştırma güncellemesi — 2026-09-05

Her strateji çalışmasından önce [tek araştırma protokolünü](docs/RESEARCH_PROTOCOL.md)
okuyun. Eski beşli kabul geçersizdir. Önceden kayıtlı plan ve zorunlu JSON/Markdown
araştırma raporu olmadan yeni sonuç yetkili aday/başarılı strateji diye sunulmaz.
Eksik kontrol PASS değildir; bağımsızlık, tekrar üretilebilirlikten farklıdır.

Bu dosya eski ML/Oracle deploy akışının yerine güncel pipeline sözleşmesini
özetler. Ayrıntılı ve bağlayıcı kaynak [`AGENTS.md`](AGENTS.md)'dir.

## Aktif akış

```text
ideas → complete blueprint → research run → validation snapshot
      → shadow bundle → durable runtime → parity → dashboard
```

Eksik blueprint backtest'e alınmaz. Research çıktısı doğrudan live config'e,
`strategies/approved/` veya `strategies/active/active.json` dosyasına yazılamaz.
Validation sonucu gözlem izniyle karıştırılmaz; canlı terfi ayrı ve kapalıdır.

## Execution ve risk

- Kapalı mum `N`, giriş bir sonraki mum açılışı `N+1`'dir.
- Çıkış: `entry + horizon - 1`; candle sürekliliği ayrıca doğrulanır.
- Fee, slippage, base/stress ve PnL birimleri execution profile'da açıkça
  tanımlanır.
- 10x araştırma profili, %5 wallet-risk budget ve %6.5 stop ceiling gibi
  değerleri bundle'dan okur; rastgele global default kullanılmaz.
- Gerçek emirler freeze boyunca kapalıdır. Safety hatasında runtime fail-closed
  durur.

## Runtime kuralları

- Her sleeve/symbol kendi pending/open lifecycle'ına sahiptir.
- Event'ler deterministic id ile idempotent yazılır; restart duplicate trade
  üretemez.
- Eksik candle/context recovery'yi `INCOMPLETE` yapar ve yeni sinyal üretmez.
- Exchange sync, state commit, audit write, partial-fill cancel veya SL safety
  başarısızsa devam edilmez.
- Eski paper işlemleri silinmez; `OPEN_AT_PAUSE` veya
  `RECONCILIATION_REQUIRED` olarak ayrı raporlanır.

## Veri ve dosya düzeni

- `analysis/runs/<run_id>/`: immutable research artifacts
- `analysis/reports/`: insan-okur index/export/legacy evidence
- `analysis/generated/`: git-ignored geçici scratch
- `logs/runtime/<runtime_id>/`: durable runtime state ve evidence
- `archive/`: taşınmış veya dondurulmuş geçmiş; runtime tarafından import edilmez
- `tests/`: canonical test matrix; cache'ler test sonucuna dahil değildir

DataFrame'leri inplace değiştirmeyin, timezone-aware datetime kullanın,
eksik/NaN değerleri açıkça yönetin ve merge/concat sonrası index'i sıfırlayın.
API anahtarlarını yalnız `.env`/environment üzerinden okuyun.

## Komutlar

```powershell
python tools/verify_layout.py
pwsh -File scripts/run_test_matrix.ps1 -Suite all
pwsh -File scripts/clean_workspace.ps1 -Apply
python deploy/shadow_preflight_check.py
```

Güncel okunabilir rapor listesi: [`analysis/reports/INDEX.md`](analysis/reports/INDEX.md).

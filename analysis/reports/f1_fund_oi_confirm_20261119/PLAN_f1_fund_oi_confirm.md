# CROWD-F1 fonlama + açık kontrat teyidi (teyitsizse yarım boyut) — ön kayıt (2026-11-19, sonuçlardan önce)

Kullanıcının getirdiği kural (2026-11-19): "Kalabalık taraf fonlama ödüyor VE açık kontrat artıyorsa F hedefi; diğer geçerli durumlarda 0.5 × F
hedefi; veri eksik / belirsizse F hedefi." Daha önce görülenler: `mechanism_20261109` betimlemesi (en iyi 20 F1 gününde funding_z yüksek, en kötü
20 günde oi_72h_z düşük; kural türetilmedi), `crowd_risk_20261015` newdata2 boyutlandırması (CM_OI, HL_FUND; farklı tanımlar, RED). Bu kuralın
kendisi test edilmedi. Canlı ve paper değişmez; geçerse en fazla PAPER-İZLEME.

## Taban
CROWD-F1: `research_core.crowd_targets(s, 0.75)` (CROWD_MA200 ağırlığı, |z24| ≥ 0.75), `crowd_economics.coin_book` maker modeli, coin başına 1/3,
REAL_USDT_BNB, BTC / ETH / SOL. Varyant aynı defterden geçer: hedef = F hedefi × m(coin, gün); küçültme / büyütme işlem maliyeti defterde.
G'nin DVT çarpanı bu deneyin dışında (kullanıcının kuralı gibi).

## Kural (sabit)
Karar zamanı t = her gün 00:00 UTC, coin başına.
- F hedefi 0 → 0.
- **Fonlama**: t − 1 s itibarıyla gerçekleşmiş son fonlama ödemesinin oranı (`futures_context/{coin}USDT_funding.parquet`, ödeme zamanı ≤ t − 1 s);
  ödeme t − 1 s'den en fazla 12 s eski. F short → teyit oran > 0; F long → teyit oran < 0. Tahmini oran kullanılmaz.
- **Açık kontrat**: `metrics_5m.sum_open_interest` (coin birimi); her nokta için `create_time + 5 dk` ≤ nokta olan son gözlem, nokta ile arası ≤ 2 s.
  Teyit: OI(t − 1 s) > OI(t − 25 s) (kesin büyük).
- **Belirsiz** (hedef F, ayrıca sayılır): fonlama eksik / bayat / sıfır; OI noktalarından biri eksik / bayat / sonlu değil / ≤ 0; iki OI eşit.
- Fonlama teyit **ve** OI teyit → m = 1; diğer geçerli durumlar → m = 0.5. Açık pozisyonlar dahil her gün yeniden uygulanır.

## Varyantlar (3; ana karar FUND_OI)
| ad | teyit koşulu |
|---|---|
| FUND_OI | fonlama ve OI ikisi (kullanıcının kuralı) |
| FUND_ONLY | yalnız fonlama (ayrıştırma) |
| OI_ONLY | yalnız OI (ayrıştırma) |
Belirsiz kuralı her varyantta kendi kullandığı girdiler için aynıdır.

## Karar ölçütü (protokol 2026-10-23 "katman"; f1_lock_add / f1_partial_tp ile aynı)
`research_eval.overlay_paired_gain` eşleştirilmiş blok bootstrap ile Sharpe kazancı (tüm dönem). PAPER-İZLEME: P(kazanç ≤ 0) ≤ 0.10 **ve**
seçim yarıları ile testte (son 11 ay) Sharpe kazancı ayrı ayrı ≥ 0 **ve** üç varyant içinde BH q ≤ 0.20. Aksi RED.
Yarım boyut maruziyeti düşürdüğü için ham getiri düşüşü tek başına red sebebi değildir; ölçüt Sharpe. İkincil: toplam getiri, maks. DD, en kötü gün,
teyitli / teyitsiz / belirsiz gün oranları, teyitli ve teyitsiz günlerde F1'in birim getirisi (betimleyici), üçlü portföy etkisi. Trial ledger
`f1_fund_oi_v1`, 3 satır.

Dönemler `research_core`: seçim 2022-03 → 2025-10 (yarılar 2024-01), test 2025-11 → 2026-10-14.

## Canlı boyutta uygulanabilirlik
Canlı G, yalnız SOL, ~10 $ (0.14 SOL). Yarım ≈ 0.07 SOL ≈ 5 $: Binance 5 $ minimumunda; fiyat düşük günlerde emir çıkmaz. Raporlanır.

## Nedensellik
Fonlama ödeme zamanı ≤ t − 1 s, OI `create_time + 5 dk` ≤ nokta. Test: t sonrası veri bozulunca m(t) değişmez; eşitlik / eksik / bayat → belirsiz.

Araç `tools/f1_fund_oi.py`, testler `tests/test_f1_fund_oi.py`. Çıktı `RESULTS_f1_fund_oi_confirm.md` + `raw/`.

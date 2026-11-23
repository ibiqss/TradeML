# Paper planı — H + XSM (sıfır ağırlıklı izleme) — taslak (2026-11-23)

Durum: **yalnızca belge.** Sunucuya hiçbir şey kurulmadı. Kurulum için kullanıcı onayı, `run_test_matrix.ps1 -Suite production` ve
`deploy/install_*.ps1` ile `deploy/deployments.jsonl` kaydı gerekir. `config/pipeline_freeze.json` canlıyı kapalı tutar; bu plan canlıyı kapsamaz.

**Değişiklik (2026-11-23, [RESULTS_xsm_robust.md](RESULTS_xsm_robust.md)):** XSM_7D_K4 sağlamlık testlerinden 1/3 geçti (PBO 0.70).
Önceden yazılan kural gereği XSM portföye **ağırlıkla girmez**; paper'da yalnızca kaydedilir. "H + 0.5 × XSM" hedefi, ileri veri gelene kadar askıda.

## Bileşenler
| bileşen | ağırlık | durum |
|---|---|---|
| H (DXG, BTC/ETH/SOL CROWD) | 1.0 | 2026-11-20'den beri sunucuda paper bacağı (`crowd_paper_lots.py` LEGS "H"); değişiklik yok |
| XSM_7D_K4_FULLU + STOP50 | **0 (kayıt)** | yeni paper kaydedici gerekiyor |
| XSM_ENS (topluluk: 7D, k 3..8 × 7 dengeleme günü eşit ortalama) | **0 (kayıt)** | aynı kaydedicide; sonradan bakılmış fikir, ileri test için ön kaydı ayrıca yazılacak |

## XSM paper kaydedici (yazılacak: `tools/xsm_paper.py`; yalnızca standart kütüphane, anahtar yok, emir yok)
1. **Her gün 00:05 UTC:**
   - tüm USDT perp'lerin 1d mumu (`/fapi/v1/klines`), funding ve `exchangeInfo` (yeni listelemeler / delist) çekilir;
   - uygunluk: en az 30 gün geçmiş ve 30 günlük medyan hacim ≥ 10 M USD;
   - kayıtlar yalnızca eklenir (append-only).
2. **Karar günü 00:05 UTC** (7D_K4 için Pazar; topluluk için her gün 1/7 alt kitap):
   - skor `r7 / σ30`; en iyi k coin long, en kötü k coin short.
   - Karar, karar anının zamanıyla `decisions.jsonl`'a bir kez yazılır.
   - İki giriş fiyatı tutulur: 00:00 açılışı (araştırmayla aynı) ve kararın yazıldığı andaki fiyat (gecikmeyi ölçmek için).
3. **Stop izleme (STOP50):**
   - Stop seviyesi girişte sabitlenir.
   - Araştırmadaki dolum "ilk 1 dakikalık geçiş" varsayıyor; günlük iş bunu ölçemez. Bu yüzden her dakika tek bir `/fapi/v1/ticker/price` isteği atılır.
   - Tetiklenince o dakikanın 1m mumu ve emir defterinin ilk 20 seviyesi kaydedilir; kayma ileriye dönük ölçülür (araştırmadaki p90: 316 bps).
4. **Defter:**
   - Günlük PnL araştırmayla aynı modelle: sabit ağırlık, taker 5 bps, gerçek funding, %1 delist cezası.
   - Ek olarak 300 ve 1 000 USD hesap için lot kısıtlı defter (min notional 5 USD).
5. **Mutabakat:** `tools/xsm_paper_parity.py`, paper defterini aynı günler için araştırma araçlarıyla yeniden hesaplar.
   Seçilen coinler birebir aynı olmalı; günlük PnL farkı izlenir.

## Değerlendirme
- **Sharpe ile karar verilmez.** XSM için `min_trl` 407 gün. 26 haftada XSM'in negatif çıkma olasılığı gerçek kenarla %17, sıfır kenarla %56; bu süre kenarı ayırmaya yetmez.
- **Takip ölçütleri:**
  - (a) coin seçimi araştırmayla %100 aynı;
  - (b) paper ile araştırma arasındaki günlük PnL farkının ortalaması mutlak değerce < 5 bps / gün;
  - (c) stop kayması araştırmadaki p90'ın içinde;
  - (d) düşüş eşikleri aşılmıyor.
- **Eşikler (Monte Carlo %99, 182 gün):**
  - XSM kolu (0.5 ağırlık varsayımıyla) düşüşü −%30;
  - H + 0.5 × XSM portföy alarmı −%35.
  - Sıfır ağırlıkta bu eşikler yalnızca "kenar kayboldu" sinyalidir.
- **Ağırlık verme koşulu** (en erken 2027 ortası):
  - yeni bir ön kayıt yazılır ve ileri seri ≥ 26 hafta olur;
  - (a)–(c) sağlanır ve XSM_ENS ya da 7D_K4 ileri dönemde H'ye katkı testini geçer.
  - O zamana kadar 1.0'a geçiş tamamen kapalı.

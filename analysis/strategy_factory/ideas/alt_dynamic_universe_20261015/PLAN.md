# Dinamik altcoin evreni (en çok işlem gören, yeterince eski) — ön kayıt (2026-10-15, getiri sonuçlarından önce)

Kullanıcı eleştirisi: önceki 13 altcoin "2020–21'den beri listede" kriteriyle seçildi; bugün hacmi düşük eski coinlere kaydı (ATOM 159., ETC 138.).
Doğru evren: en çok işlem gören, popüler ve yeni listeleme çöküş riski düşük coinler — geleceği görmeden, her ay o güne kadarki veriyle.

## Evren kuralı (getiri verisine bakmadan sabit)
- Aday: Binance USD-M USDT perpetual'larının tamamı, sonradan listeden çıkanlar dahil (Binance Vision arşivi).
- Hariç: BTC, ETH, SOL (P3'te); stablecoin kontratları (USDC, FDUSD, TUSD, BUSD, USDP, DAI); endeks/sepet kontratları (BTCDOM, DEFI, *INDEX);
  hisse, ETF ve emtia kontratları (XAU, XAG, CL, BZ, NVDA, MSTR vb. — kripto olmayan dayanak).
- Her ayın ilk günü: son 90 günün ortalama günlük quote hacmine göre ilk 15 altcoin; yalnız o güne kadar en az 180 gün işlem görmüş olanlar.
- Evren o ay sabit; delist olan coin delist gününden sonra düz.

## Test (veri indirildikten sonra)
Kurallar alt_program ile aynı (OWN, BTC, A1, A2, A3, A4, OWN_BR); ana sepet = her coinde 7 kuralın ortalaması (alt_coin_specific'te en iyi çıkan,
"AVG7"); A3 ve A1 ayrıca raporlanır. Coin ağırlığı 1/15, taker 10 bps/taraf, funding gerçek. Bybit verisi olmayan coinde A4 o coin için düz.
Dönemler aynı (seçim 2022-03 → 2025-10, son 11 ay, son 3 ay). Karşılaştırma: aynı motorda önceki sabit 13 coin AVG7 sepeti ve P3.
Ölçüt: dinamik evren AVG7 seçim Sharpe'ı sabit 13 coin AVG7'den yüksek VE son 11 ayda Sharpe ≥ sabit − 0.1. P3'e göre kalan alfa raporlanır.
Araç: `tools/universe_scan.py` (evren), `tools/alt_dynamic.py` (test).

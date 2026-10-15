# Altcoin programı: altı kural ve bileşik — ön kayıt (2026-10-15, sonuçlardan önce)

Amaç: BTC/ETH/SOL dışındaki 13 altcoinde (AVAX, LTC, DOT, NEAR, BCH, TRX, ATOM, ETC, XRP, BNB, DOGE, ADA, LINK; FIL verisi yok) çalışan bir
CROWD bacağı. Kurallar bugünkü bulgulardan türetildi (crowd_multicoin, crowd_context, crowd_sizing) → aynı tarihte görülmüş; sonuç kanıt
değil, forward adayı. Araç `tools/alt_program.py`. Veri: crowd_multicoin evreni (xcoins14_20261015 + xcoins_20261013, Bybit 14),
BTC/ETH/SOL refresh_20261014; bağlam tanımları crowd_context_all.ctx_frame ile aynı.

## Ortak tanımlar
- z24: coinin global hesap L/S oranının 90 g z'sinin 24 s ortalaması. SMA boyutu: coinin 200 g SMA'sıyla aynı yön ×1, ters ×0.5.
- Kalabalık yaygınlığı çarpanı (crowd_sizing S_BREADTH): diğer 15 coinden (BTC/ETH/SOL + 12 altcoin) kalabalık yönünde |z24| > 0.5 olanların
  oranı, son 365 günlük yüzdeliği ≤ 1/3 → 0.5, ≥ 2/3 → 1.5, arası 1.
- Motor: günlük 00:00 karar, 24 s tutma, coin başına 1/13 özsermaye (A5 hariç), taker 10 bps/taraf (ana) ve 6 bps/taraf (karma maker, ikincil),
  gerçek funding.

## Kurallar
- A1: BTC'nin CROWD_MA200 ağırlığı (BTC z24 ve BTC SMA) × yaygınlık çarpanı (BTC'nin kalabalık yönünde).
- A2: kendi z24'ü |z24| > 1 ise kalabalığa karşı; yalnız diğer coinlerin ortalama z24'ü aynı kalabalık yönünde > 0.5 ise; SMA boyutu.
- A3: BTC z24 tarafı (±0.5) ve kendi z24 tarafı (|z24| > 1) aynıysa işlem, değilse düz; SMA boyutu.
- A4: Binance z24 ve Bybit z24 aynı yönde ±0.5 ötesindeyse işlem (XF); SMA boyutu.
- A5: A1, coin ağırlıkları ∝ 1 / son 60 günlük günlük oynaklık (altcoinler arasında toplam 1).
- A6: her ayın ilk günü yalnız son 365 gün verisiyle: crowd_move ≥ altcoin medyanı → kendi sinyali (CROWD_MA200); değilse oi_to_volume ≤
  medyan → BTC sinyali (A1'in ağırlığı); değilse dışarıda; × yaygınlık çarpanı.
- COMBO: A1–A6 sepetlerinin günlük getirileri, her biri seçim döneminde aynı oynaklığa ölçeklenip eşit ağırlıkla ortalanır (sabit).

## Değerlendirme
Hepsi P3-BASE (BTC/ETH/SOL taker) seçim oynaklığına risk eşitli. Seçim 2022-03 → 2025-10; son 11 ay ve son 3 ay betimleyici.
Raporlanan: yıllık %, Sharpe, maks DD, Calmar, en iyi 5 gün hariç; coin bazında seçim net işareti; altcoin sepetinin P3 ile korelasyonu ve P3'e göre
kalan alfa (Newey-West 5 gecikme t; seçim ve tüm dönem).
"Altcoin bacağı olur" ölçütü (yalnız seçim dönemi): sepet Sharpe ≥ 1.0 VE P3'e göre kalan alfa t ≥ 1.65 VE 13 coinin ≥ %60'ında net > 0.
Geçen kural(lar) ve COMBO paper'a ayrı bacak adayı; P3-BASE resmî forward değişmez.

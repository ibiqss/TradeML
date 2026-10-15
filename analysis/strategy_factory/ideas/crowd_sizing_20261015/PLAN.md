# CROWD boyutunu hacim patlaması ve kalabalık yaygınlığına göre ayarlamak — ön kayıt (2026-10-15, sonuçlar hesaplanmadan)

Kaynak: crowd_context_20261015 (52c68869). Hacim patlaması (volume_z) ve piyasa geneli kalabalık yaygınlığı (breadth_crowd) üç karar kümesinde
aynı yönde çıktı ama ölçütü geçmedi. Bu test o iki aileyi NEDENSEL boyut kuralına çevirir. Fikir aynı dönemin sonuçlarından geldiği için
sonuç kanıt değil, yalnız forward adayı olur. Araç `tools/crowd_sizing.py`. Kararlar CROWD_MA200 ile aynı (taraf, SMA boyutu değişmez).

## Ölçüler (her coin, her 00:00)
- vol_pct: volume_z'nin (24s quote hacim, 90g z) son 365 günlük yüzdeliği (en az 120 gün), kendi değeri dahil.
- breadth_pct: kalabalık yönünde aşırı (|z24| > 0.5, kalabalık yönü = −işlem tarafı) olan diğer 15 coinin oranı (BTC/ETH/SOL + 13 altcoin,
  crowd_multicoin evreni); kalabalık long ise "long-aşırı oranı", short ise "short-aşırı oranı" serisinin son 365 günlük yüzdeliği.
## Kurallar (çarpan, CROWD_MA200 ağırlığına uygulanır)
- S_VOL: vol_pct ≤ 1/3 → 0.5, ≥ 2/3 → 1.5, arası 1.
- S_BREADTH: breadth_pct için aynı.
- S_BOTH: iki çarpanın ortalaması.
## Değerlendirme
P3 (BTC/ETH/SOL), taker 10 bps ve maker (crowd_economics L1b dolum modeli) ayrı; P3-BASE seçim oynaklığına risk eşitli; seçim 2022-03 → 2025-10,
son 11 ay ve son 3 ay betimleyici; @%20 oynaklık yıllık getiri. Karar (crowd_economics ile aynı): "işe yarıyor" = seçimde Calmar ve Sharpe
P3-BASE'ten iyi VE son 11 ayda Sharpe ≥ P3-BASE − 0.1. İkincil: aynı kurallar altcoin BTC-sinyal bacağında (13 altcoin, eşit ağırlık), ayrı rapor.

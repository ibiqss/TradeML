# CROWD kenarından daha fazla ekonomik getiri — ön kayıt (2026-10-15, sonuçlar hesaplanmadan)

Yeni sinyal yok. CROWD_MA200'ün (ve crowd_multicoin_20261015'te bulunan BTC-sinyali / coin-özelliği ilişkilerinin) uygulama ekonomisini
iyileştiren dört kaldıraç. Görülmüş dönem → keşif; özellik kuralı aynı dönemde bulunduğu için L4 "kısmen veriden esinlenmiş" etiketlidir.
Araç `tools/crowd_economics.py`. Veri: refresh_20261014 (BTC/ETH/SOL 1h + 5m), xcoins14_20261015 + xcoins_20261013 (13 altcoin, FIL yok),
xcoinsC_20261015 (SUI, 1000PEPE, ARB, OP, APT; WIF yok), Bybit 14 + C.

## Kaldıraçlar (her biri tek, önceden sabit ayarla)
- L1 maliyet: (a) taker 10 bps/taraf (bugünkü); (b) maker 2 bps/taraf + dolum modeli: 00:00 kararında karar kapanışına limit, sonraki 60 dk'da fiyat
  en az 1 bps geçerse dolar, dolmazsa 60. dakikada taker 6 bps (maker_execution_20261014 ile aynı kural). Dolum modeli yalnız 5m verisi olan
  BTC/ETH/SOL'da; altcoinlerde (b) yerine düz 6 bps/taraf (karışık) varsayımı, ayrı etiketli.
- L2 işlem azaltma: (a) histerezis: |z24| > 0.5 ile gir, pozisyon z24 aynı tarafta ve |z24| > 0.25 iken korunur; (b) en az 3 gün tutma
  (yeni sinyal yoksa 3 güne kadar aynı ağırlıkla devam). SMA boyut kuralı değişmez.
- L3 risk dağılımı: coin ağırlığı ∝ 1 / son 60 günün günlük oynaklığı (nedensel), toplam ağırlık eşit-ağırlık portföyle aynı ortalama brüt
  maruziyete normalize; eşit ağırlıkla (1/N) karşılaştırılır.
- L4 dinamik evren (her ayın ilk günü, yalnız son 365 günün verisi): uygun coin = en az 365 gün kalabalık verisi olan; her coin için
  crowd_move ve oi_to_volume; crowd_move ≥ uygun coinlerin medyanı → kendi sinyali (BASE); değilse oi_to_volume ≤ medyan → BTC sinyali
  (BTCSIG_BTCREG); ikisi de değilse dışarıda. BTC/ETH/SOL her zaman kendi sinyaliyle içeride. Ağırlık L3 ile.

## Değerlendirme
Seçim 2022-03-01 → 2025-11-01, son 11 ay 2025-11-01 → 2026-10-14 (betimleyici), son 3 ay. Hepsi P3-BASE'in seçim oynaklığına risk eşitli.
Kombinasyonlar: P3 × {L1a, L1b} × {—, L2a, L2b} × {EW, L3}; L4 evreni × {L1a, L1b(6 bps)} × {—, L2a, L2b} (ağırlık L3).
Raporlanan: yıllık getiri, Sharpe, maks DD, Calmar, yıllık maliyet ve işlem devri, en iyi 5 gün hariç getiri; ayrıca sabit risk bütçesinde
(yıllık %20 oynaklık hedefi) yıllık getiri, kullanıcıya "ne kadar kazandırır" sorusunun karşılığı olarak.
Karar: her kaldıraç ayrı ayrı "işe yarıyor" = seçim döneminde Calmar ve Sharpe ikisi de P3-BASE'ten iyi VE son 11 ayda Sharpe kötüleşmiyor
(≥ P3-BASE − 0.1). İşe yarayanların birleşimi paper'a eklenir; L4 yalnız izlenir (kısmen veriden esinlenmiş).

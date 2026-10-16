# Çapraz varlık (makro) ve perakende ilgisi ile bağımsız edge — ön kayıt (2026-10-16, sonuçlardan önce)

Veri `data/snapshots/macro_attention_20261016` (FRED + Wikimedia; bilinme gecikmeleri: hisse/VIX D+1, faiz/HY D+2, dolar D+7,
Wikipedia D+2, hepsi 00:00 UTC). Araç `tools/macro_attention_edge.py`. Kitap: BTC/ETH/SOL perp eşit 1/3, 00:00 karar, taker 10 bps/taraf +
gerçek funding; ufuk H ∈ {1 gün, 3 gün kademeli}. z = 90 gözlemlik kayan z (min 60). Seçim 2022-03 → 2025-10 (yarılar 2022-03 → 2023-12 /
2024-01 → 2025-10), test 2025-11 → 2026-10-14. 5 günden eski değer kullanılmaz.

| kod | özellik | sinyal (önceden sabit yön) |
|---|---|---|
| M1 EQ_LEAD | Nasdaq günlük getirisi z (yalnız yeni kapanış bilindiği gün) | |z| > 1 → aynı yön (devam) |
| M2 VIX | VIX günlük log değişimi z (yalnız yeni kapanış günü) | z > 1.5 → short, z < −1.5 → long |
| M3 HY | HY tahvil spread'inin 5 gözlemlik değişimi z | z > 1 → short, z < −1 → long |
| M4 REAL | 10 yıllık reel faizin 20 gözlemlik değişimi z | z > 1 → short, z < −1 → long |
| M5 DOLLAR | geniş dolar endeksinin 20 gözlemlik değişimi z | z > 1 → short, z < −1 → long |
| M6 EQ_GAP | Nasdaq 5 günlük getirisi z − coinin 5 günlük getirisi z | > 1.5 → long (kripto yetişir), < −1.5 → short |
| A1 ATTN | coinin Wikipedia ilgisi log(7g ort / 90g ort) z | z > 1 → short, z < −1 → long (karşıt) |
| A2 FOMO | ilgi z > 1 ve coinin 7 günlük getirisi > 0 → short; ilgi z > 1 ve getiri < 0 → long | |

16 test. Kabul (hepsi): seçim Sharpe ≥ 0.7; iki yarı da pozitif; test Sharpe > 0; dairesel kaydırma (özellik 500 kez ≥ 90 gün kaydırılır)
p ≤ 0.05 ve 16 test üzerinde Holm ≤ 0.10; CROWD P3 (maker) ile seçim korelasyonu < 0.3; aynı riskte %30 ağırlıkla CROWD'a eklenince
birleşik seçim Sharpe'ı CROWD'unkinden yüksek. Not: canlı kullanımda FRED gecikmeli yayınlar; kabul edilen olursa gerçek zamanlı kaynak
gerekir (araştırma sonucu bunu değiştirmez, çünkü değerler bilinme anından sonra kullanılıyor).

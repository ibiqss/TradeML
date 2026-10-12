# Çoklu zaman dilimi "sıkışan kalabalık" playbook'ları — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/mtf_trap_wf.py`; protokol `tools/playbook2_wf.run` (walk-forward plato seçimi 2022-03 → 2024-07, test
2024-07 → 2026-10, BH q ≤ 0.10 tek yönlü, ızgara test medyanı üstü, bağlam zamanlama null'u ≤ 0.10; 20 bps, funding, stop 24h ucu).
Amaç: K2/C4 mekanizmasını (trende karşı kaldıraçla binen kalabalığın sıkışması) daha hızlı ölçekte kurup işlem sayısını artırmak.
K2/C4 sonuçları görüldü.

Tanımlar: 4h trend skoru T4 = ortalama işaret(24/48/96/192 saatlik getiri); d4 = işaret(T4), |T4| ≥ 0.5. 18 saatlik getiri,
perp CVD ve OI değişiminin 90 g z'leri (r18_z, cvd18_z, oi18_z). "Önceki 2h ucu" = son 2 saatlik mumun tepe/dibi.

| kod | bileşenler | koşullar | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|
| F1 hızlı C4 | 4h trend + 18h karşı hareket + karşı agresif akış + OI + geri alma | r18_z·d4 ≤ −p1, cvd18_z·d4 ≤ −p2, oi18_z ≥ p3; tetik 6 saat içinde önceki 2h ucunu d4 yönünde geri alma | {1, 1.5, 2} | {0, 0.5, 1} | {0, 0.5, 1} | H {12, 24, 48} |
| F2 hızlı K2 | 4h trend + 18h karşı hareket + OI + funding karşı tarafta + Coinbase/taker teyit | r18_z·d4 ≥ ... karşı hareket r18_z·d4 ≤ −p1, oi18_z ≥ p2, funding z·d4 ≤ 0; teyit d4·Coinbase primi z ≥ 0 ve d4·(taker alış 4h − 0.5) ≥ 0; tetik W saat içinde önceki 2h ucunu d4 yönünde geri alma | {0.5, 1, 1.5} | {0, 0.5, 1} | W {3, 6, 12} | H {12, 24, 48} |
| F3 günlük trend + 4h geri çekilme bitişi | günlük trend + 4h trend karşı + OI + 4h trendin geri dönüşü + perp akış | d = işaret(TSMOM), |TSMOM| ≥ 0.5; r72_z·d ≤ −p1; oi72_z ≥ p2; tetik W saat içinde T4·d ≥ 0.5'e dönüş; teyit cvd24_z·d ≥ 0 | {0.5, 1, 1.5} | {0, 0.5, 1} | W {6, 12, 24} | H {48, 72, 168} |

Zamanlama null bağlamları: F1, F2 |T4| ≥ 0.5 saatler (yön d4); F3 |TSMOM| ≥ 0.5 saatler (yön işaret(TSMOM)).
F3 kurulumu T4·d < 0.5 iken (4h trend henüz dönmemişken) aranır.

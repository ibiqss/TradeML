# CVD × OI ailesi — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/cvd_oi_wf.py`; yürütme, walk-forward ve zamanlama null'u `tools/playbook2_wf.py` (34297952) ile aynı:
seçim 2022-03 → 2024-07 plato skoru (eğitimde ≥ 30 işlem, net > 0), test 2024-07 → 2026-10 dokunulmadan; 20 bps, funding,
stop LONG son 24h dibi / SHORT son 24h zirvesi, saatlik stop kontrolü.

Tanımlar (saatlik, bilinme zamanı): N saatlik normalize CVD = Σ(taker alış − taker satış) / Σ hacim (perp: historical 1h
delta_volume; spot: 2·taker_buy_volume − volume). r_N = log getiri. OI_N = log değişim. Hepsinin z'si son 90 gün (en az 30 gün).
d = işlem yönü.

| kod | mekanizma | koşullar (karar saati = giriş, aynı mum) | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|
| C1 tuzağa düşen agresörler | fiyat ile CVD ters, OI artıyor → agresörler sıkışır | |r_z| ≥ p1, işaret(r)·cvd_z ≤ −p1, oi_z ≥ p2; d = işaret(r) | {1, 1.5, 2} | {0, 0.5, 1} | N {12, 24, 72} | H {12, 24, 48} |
| C2 diverjans + kaldıraç azalması | fiyat ile CVD ters, OI düşüyor | |r_z| ≥ p1, işaret(r)·cvd_z ≤ −p1, oi_z ≤ p2; H = 24 | {1, 1.5, 2} | {0, −0.5, −1} | N {12, 24, 72} | yön {fiyatı takip, fiyatı fade, TSMOM ile aynıysa takip} |
| C3 spot–perp CVD ayrışması | spot agresörleri öncü | spot cvd_z·d ≥ p1 ve perp cvd_z·d ≤ −p1 | {0.5, 1, 1.5} | fiyat filtresi {yok, r·d > 0, r·d < 0} | N {12, 24, 72} | H {12, 24, 48} |
| C4 trende karşı agresörler (K2'nin CVD'li, iki yönlü hali; K2 sonucu görüldü) | trende karşı agresif yeni pozisyon → sıkışır | TSMOM·d ≥ 0.5; N = 72: r_z·d ≤ −p1, cvd_z·d ≤ −p2, oi_z ≥ p3; tetik 12 saat içinde kapanış önceki 4h ucunu d yönünde aşar | {0.5, 1, 1.5} | {0, 0.5, 1} | {0, 0.5, 1} | H {24, 48, 72} |

Zamanlama null bağlamı: C1 tüm saatler, yön işaret(r_N); C2 tüm saatler, seçilen yön kuralı; C3 tüm saatler, yön işaret(spot cvd_z);
C4 |TSMOM| ≥ 0.5 saatler, yön işaret(TSMOM).

## Geçme şartları (hepsi; playbook2 ile aynı)
Test ≥ 20 işlem ve net > 0; tek yönlü test p, 4 playbook üzerinde BH q ≤ 0.10; seçilen nokta ızgara test medyanının üstünde;
zamanlama null payı ≤ 0.10.

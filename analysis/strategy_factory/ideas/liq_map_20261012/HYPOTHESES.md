# Likidasyon haritası playbook'ları — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/liq_map_wf.py`; protokol `tools/playbook2_wf.run` (34297952; walk-forward plato seçimi 2022-03 → 2024-07,
test 2024-07 → 2026-10, BH q ≤ 0.10 tek yönlü, ızgara test medyanının üstü, bağlam zamanlama null'u payı ≤ 0.10; 20 bps, funding,
yapısal stop 24h ucu).

## Harita modeli (coin başına, saatlik, 2022-01-01'den; başlangıç OI'si ilk fiyatta yarı long yarı short)
- Fiyat ızgarası: log fiyatta 0.25% genişlikte kutular. Kaldıraç katmanları L ∈ {10, 25, 50}, eşit pay.
  Likidasyon fiyatı: long E·(1 − 0.9/L), short E·(1 + 0.9/L).
- Her saat (mum kapanışında): (1) mumun dibi long likidasyon fiyatına ulaşan/aşan long kutuları silinir (long likidasyonu kaydı),
  tepesi short likidasyon fiyatına ulaşan short kutuları silinir; (2) kalan değişim = ΔOI + o saatin modellenen likidasyonları.
  Pozitifse tipik fiyat ((H+L+C)/3) kutusuna eklenir: long payı = taker alış hacmi / hacim, short payı = kalanı (katmanlara eşit).
  Negatifse long kitabından |değişim| × taker satış payı, short kitabından × taker alış payı, kitaplar içinde orantılı düşülür.
- Özellikler (toplam modellenmiş OI'ye oranla): X ∈ {%2, %3, %5} içinde aşağıdaki long likidasyonları (LL_X) ve yukarıdaki short
  likidasyonları (SL_X); zararda long payı (girişi fiyatın üstünde olan long / tüm long), zararda short payı; short kitap payı;
  son N ∈ {4, 12, 24} saatte modellenen long/short likidasyonları (LQL_N, LQS_N). z = 90 g.

## Playbook'lar
| kod | mekanizma | koşullar | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|
| M1 likidite mıknatısı | fiyat yakın büyük likidasyon kümesine çekilir | d = işaret(z(SL_X − LL_X)), |z| ≥ p2; giriş aynı mum | X {2, 3, 5}% | {1, 1.5, 2} | bağlam {yok, d = işaret(TSMOM), d = −işaret(TSMOM)} | H {12, 24, 48} |
| M2 süpürme ve geri alma | likidasyon dalgası tükenince dönüş | z(LQL_N) ≥ p1 → LONG, z(LQS_N) ≥ p1 → SHORT (ikisi birden ise yok); tetik 12 saat içinde önceki 4h ucunu d yönünde geri alma | {1.5, 2, 2.5} | N {4, 12, 24} | bağlam (M1 gibi) | H {24, 48, 72} |
| M3 zarardaki kalabalık + trend + akış | trende karşı kalabalık zararda ve büyük → sıkışır | d = işaret(TSMOM), |TSMOM| ≥ 0.5; trende karşı tarafın zarardaki payı ≥ p1; o tarafın kitap payı ≥ p2; perp CVD 24h z · d ≥ 0; tetik W saat içinde önceki 4h ucunu d yönünde geri alma | {0.6, 0.7, 0.8} | {0.5, 0.55, 0.6} | W {6, 12, 24} | H {48, 72, 168} |

Zamanlama null bağlamları: M1 tüm saatler (yön işaret(z), bağlam filtresi); M2 tüm saatler (yön işaret(z(LQL_N) − z(LQS_N)), bağlam filtresi);
M3 |TSMOM| ≥ 0.5 saatler (yön işaret(TSMOM)).

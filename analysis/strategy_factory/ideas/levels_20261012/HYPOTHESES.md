# Piyasa yapısı / seviye playbook'ları — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/levels_wf.py`; protokol `tools/playbook2_wf.run` (walk-forward plato seçimi 2022-03 → 2024-07, test
2024-07 → 2026-10, BH q ≤ 0.10 tek yönlü, ızgara test medyanı üstü, bağlam zamanlama null'u ≤ 0.10; 20 bps, funding, stop 24h ucu).

## Seviyeler (saatlik, yalnız kapanmış veriyle)
- AVWAP(L): yükseliş trendinde son L günün en düşük dibinden, düşüşte en yüksek tepesinden başlatılan hacim ağırlıklı ortalama fiyat
  (tipik fiyat × hacim).
- Hacim profili(N): son N günün saatlik hacmi, mumun [dip, tepe] aralığına eşit dağıtılarak log fiyatta %0.25 kutulara; POC = en
  hacimli kutu; value area = en hacimli kutulardan başlayarak hacmin %70'ini kapsayan kutuların [alt, üst] sınırı (VAL, VAH);
  karar anında bir önceki saatin profili kullanılır.
- PWH / PWL: bir önceki UTC haftasının (Pzt–Paz) tepe ve dibi; hafta kapanınca bilinir.

## Playbook'lar
| kod | bileşenler | koşullar | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|
| V1 trendde AVWAP testi | trend + AVWAP + OI + taker akışı + geri alma | d = işaret(TSMOM), |TSMOM| ≥ 0.5; mum AVWAP'a δ içinde değer (LONG: dip ≤ AVWAP(1+δ) ve kapanış ≥ AVWAP(1−δ); SHORT ayna); OI filtresi; teyit d·(taker alış 4h − 0.5) ≥ 0; tetik 12 saat içinde önceki 4h ucunu d yönünde geri alma | δ {0.5, 1, 2}% | L {14, 30, 60} g | OI {yok, OI 24h z ≥ 0, ≤ 0} | H {48, 72, 168} |
| V2 range'de başarısız müzayede | yatay bağlam + value area + kısılan agresörler + geri dönüş | |TSMOM| ≤ 0.25; kapanış VAH üstüne çıkar, W saat içinde VAH altına döner → SHORT (VAL ayna → LONG); teyit: dönüş anında d·perp CVD 12h z ≤ −p3 | N {7, 14, 30} g | W {4, 8, 12} | p3 {0, 0.5, 1} | H {12, 24, 48} |
| V3 trendde kabul gören value kırılımı | trend + value area + kabul süresi + OI + spot akış | d = işaret(TSMOM), |TSMOM| ≥ 0.5; son A saatin tüm kapanışları value area'nın d yönlü sınırının ötesinde (ilk kez A'ya ulaştığı saat); OI 24h z ≥ p3; spot CVD 24h z·d ≥ 0; giriş aynı mum | N {7, 14, 30} g | A {2, 4, 8} | p3 {0, 0.5, 1} | H {24, 48, 72} |
| V4 haftalık seviye süpürmesi | haftalık seviye + süpürme + OI düşüşü + geri alma + bağlam | dip < PWL (süpürme) → W saat içinde kapanış > PWL ve o anda OI 4h z ≤ −p2 → LONG; PWH ayna → SHORT | W {2, 6, 12} | p2 {0, 0.5, 1} | bağlam {yok, d = işaret(TSMOM), d = −işaret(TSMOM)} | H {24, 48, 72} |

Zamanlama null bağlamları: V1 ve V3 |TSMOM| ≥ 0.5 saatler (yön işaret(TSMOM)); V2 |TSMOM| ≤ 0.25 saatler (yön −işaret(kapanış − POC));
V4 bağlam filtresini sağlayan saatler (yön −işaret(kapanış − (PWH+PWL)/2)).

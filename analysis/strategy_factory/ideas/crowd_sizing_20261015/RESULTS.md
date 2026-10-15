# CROWD boyutunu hacim patlaması / kalabalık yaygınlığına göre ayarlamak — sonuçlar (2026-10-15; aday, kanıt değil)

Plan: PLAN.md (commit 0fe08c3a). Araç `tools/crowd_sizing.py`; ham `crowd_sizing.json`. Hepsi P3-BASE (taker) seçim oynaklığına risk eşitli.

| ayar | seçim yıllık % / Sharpe / DD / Calmar | son 11 ay % / Sharpe / DD | en iyi 5 gün hariç | son 3 ay | @%20 oynaklık seçim / son 11 ay |
|---|---|---|---|---|---|
| P3 taker BASE (bugün) | 51.8 / 1.42 / −25.3 / 2.05 | 52.1 / 1.42 / −17.8 | +0.8 | +4.4 | 30.3 / 30.6 |
| P3 taker S_VOL | 51.1 / 1.40 / −23.8 / 2.15 | 58.9 / 1.50 / −18.6 | −2.6 | +6.0 | 29.9 / 34.1 |
| P3 taker S_BREADTH | 47.1 / 1.32 / −24.8 / 1.90 | 77.6 / 2.02 / −11.9 | +12.5 | +4.5 | 27.8 / 43.0 |
| P3 taker S_BOTH | 50.9 / 1.40 / −24.0 / 2.12 | 71.2 / 1.80 / −14.6 | +6.8 | +5.4 | 29.7 / 40.1 |
| P3 maker BASE | 58.9 / 1.56 / −22.8 / 2.59 | 59.0 / 1.55 / −17.0 | +5.4 | +5.6 | 33.9 / 34.1 |
| **P3 maker S_VOL** | **60.3 / 1.58 / −20.6 / 2.92** | **68.4 / 1.67 / −17.6** | +3.2 | +7.6 | **34.5 / 38.9** |
| P3 maker S_BREADTH | 54.4 / 1.47 / −23.7 / 2.30 | 86.2 / 2.16 / −11.5 | +17.7 | +5.8 | 31.6 / 47.2 |
| P3 maker S_BOTH | 59.1 / 1.56 / −21.7 / 2.73 | 80.4 / 1.96 / −13.7 | +12.3 | +6.9 | 33.9 / 44.6 |
| Altcoin BTC sinyali, BASE | 31.4 / 0.99 / −35.8 / 0.88 | 20.0 / 0.74 / −21.3 | −15.7 | +17.6 | 19.5 / 13.0 |
| Altcoin BTC sinyali, S_BREADTH | 36.6 / 1.10 / −34.7 / 1.06 | 55.4 / 1.59 / −15.6 | +4.8 | +25.8 | 22.3 / 31.9 |

## Önceden yazılı karar (aynı bacak ve maliyetteki BASE'e göre: seçim Calmar ve Sharpe daha iyi + son 11 ay Sharpe ≥ −0.1)
- Geçen: **P3 maker S_VOL** (maker BASE'e göre Calmar 2.59 → 2.92, Sharpe 1.56 → 1.58, son 11 ay 1.55 → 1.67); altcoin BTC-sinyal bacağında
  S_BREADTH ve S_BOTH. Ayrıca P3 maker BASE (crowd_economics ile aynı).
- Sınırda kalan: P3 maker S_BOTH (Calmar daha iyi, seçim Sharpe'ı eşit 1.56) ve taker S_VOL / S_BOTH (Calmar daha iyi, Sharpe 0.02 düşük).
- S_BREADTH seçim döneminde zayıf, son 11 ayda çok güçlü (Sharpe 2.0–2.2): bağlam çalışmasındaki yarı farkıyla tutarlı (ilk yarı +6, ikinci
  yarı +23 bps) → yakın dönem rejimine bağlı bir etki olabilir; forward'da ayrı izlenmeli.
- Hacim (S_VOL) iki dönemde de aynı yönde ama küçük; yaygınlık (S_BREADTH) daha büyük ama dönemsel.

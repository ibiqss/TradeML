# Coin bazında kural seçimi önceden yapılabilir mi — sonuç (2026-10-15)

Plan: PLAN_coin_specific.md (209dc06c). Araç `tools/alt_coin_specific.py` (alt_program.build() ile aynı kurallar; refactor sonrası alt_program.json
birebir aynı); ham `alt_coin_specific.json`.

## 1 — Kalıcılık (2022-03 → 2025-10 sıralaması vs son 11 ay)
Coin içi 7 kuralın Sharpe sıralaması iki dönem arasında ortalama Spearman **−0.07** (permütasyon p 0.72); 13 coinin 6'sında pozitif.
Seçimdeki en iyi kural, son 11 ayda o coinin kural medyanını yalnız **6/13** coinde geçiyor (yazı-tura).
Örnekler: LTC seçimde en iyi A2 (0.82) → son 11 ay −0.94; ATOM A4 (0.99) → −0.80; XRP A3 (1.06) → −0.11. Tutan: AVAX, DOT, NEAR (A1).

## 2 — İleriye kayan seçim (her 6 ayda bir son 18 aya göre, 2023-09 → 2026-10)
| | Sharpe | toplam (aynı oynaklık) | maks DD | son 11 ay |
|---|---|---|---|---|
| WF_PICK (coin bazlı seçim) | 0.91 | +84% | −38% | +13% |
| A3 herkese aynı | 1.03 | +102% | −24% | +30% |
| **7 kuralın ortalaması, herkese aynı** | **1.27** | **+143%** | −31% | **+40%** |
| Rastgele kural (1000 çekiliş) | medyan 1.13, %90 1.46 | | | |
Coin bazlı seçim rastgele seçimin %20'sinde kalıyor.

Karar: **değerli değil.** Coin bazında "bu coinde şu kural çalışır" seçimi önceden yapılamıyor; geçmişte en iyi olanı seçmek rastgeleden kötü.
En iyi sonuç, her coinde bütün kuralların ortalamasını almak (çeşitlendirme).

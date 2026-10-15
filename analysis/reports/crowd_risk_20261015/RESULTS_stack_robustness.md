# CROWD birleşik tasarımın uydurma kontrolü — sonuç (2026-10-15)

Plan: PLAN_stack_robustness.md (609916e0). Araç `tools/crowd_stack_robust.py`; ham `crowd_stack_robust.json`. Hepsi %30 oynaklığa ölçekli (yıllık %).

## 16 tasarım: tüm veri vs dışı-örnek (2023-01 → 2026-10, her yıl yalnız geçmişe göre ölçeklenmiş)
| tasarım | tüm veri Sharpe / yıllık / DD | 2023+ dışı-örnek Sharpe / yıllık / DD |
|---|---|---|
| resmî (taker) | 1.42 / 46.5 / −22.7 | 1.33 / 34.6 / −21.2 |
| limit emir | 1.56 / 52.6 / −20.5 | 1.48 / 39.4 / −19.0 |
| limit + hacim | 1.60 / 54.7 / −18.3 | 1.48 / 39.5 / −17.1 |
| limit + yaygınlık | 1.61 / 55.2 / −21.7 | 1.74 / 46.3 / −18.8 |
| limit + DVT | 1.71 / 59.8 / −20.0 | 1.72 / 60.4 / −20.3 |
| limit + hacim + DVT | 1.74 / 61.3 / −18.1 | 1.72 / 58.9 / −18.3 |
| **limit + yaygınlık + DVT** | 1.78 / 63.4 / −22.3 | **1.83 / 67.4 / −22.6** |
| limit + hacim + yaygınlık + DVT | 1.80 / 64.3 / −20.5 | 1.82 / 65.3 / −20.4 |

## 1 — Yıllık ileriye kayan seçim
Seçimler: 2023 limit+hacim, 2024 limit+hacim+DVT, 2025 limit+hacim+DVT, 2026 hepsi. Seçim sürecinin dışı-örnek sonucu: **Sharpe 1.68, yıllık 53.9%, DD −18.3%**
(resmî 1.33 / 34.6% / −21.2%; 16 tasarım ortalaması 1.65 / 49.3%). Tüm veride en iyi tasarımın aynı dönemdeki değeri 1.82 / 65.3% → uydurma payı ≈ 0.14 Sharpe.
## 2 — Parametre platosu (hepsi birlikte tasarımı, 90 ayar)
Sharpe min 1.49 / medyan 1.71 / maks 1.85; merkez 1.80 (90 içinde 11.) → medyan merkezin %95'i: **plato sağlam**.
## 3 — Altcoinlere transfer (13 altcoin, tek coin, kendi sinyali)
Sharpe'ı artırdığı coin oranı: **yaygınlık %77 (10/13)**, hacim %38 (5/13), DVT %46 (6/13).
## 4 — Deflated Sharpe
N = 16 olasılık 0.9999, N = 300 olasılık 0.9998 (tasarımlar birbirine çok benzediği için deneme varyansı küçük; tarih görülmüş → teşhis).

## Önceden yazılı karar ve okuma
Kural: final = en sık seçilen tasarım (limit + hacim + DVT), transferi tutmayan bileşen çıkarılır → hacim (%38) ve DVT (%46) çıkar → **katı sonuç: yalnız limit emir.**
Okuma: bileşenler eşit değil.
- Limit emir: uygulama kazancı, uydurma riski yok.
- **Yaygınlık:** platoda sağlam, altcoinlere taşınıyor (10/13), dışı-örnekte limit emre +0.26 Sharpe ekliyor → en güvenilir sinyal bileşeni.
- DVT: P3'te dışı-örnekte istikrarlı katkı (+0.24 Sharpe), tek altcoinde taşınmıyor (portföy düzeyinde etkili, tek coinde değil) → kısmi kanıt.
- Hacim boyutu: dışı-örnekte katkı yok (1.48 → 1.48), altcoinlere taşınmıyor → **en zayıf bileşen; bırakılmalı.**
Uygulama önerisi (kural dışı, kullanıcı kararı): paper ana aday limit + yaygınlık + DVT; ikincil limit + yaygınlık; kontrol resmî.

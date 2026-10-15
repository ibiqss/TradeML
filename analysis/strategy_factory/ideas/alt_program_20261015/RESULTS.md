# Altcoin programı: altı kural ve bileşik — sonuçlar (2026-10-15; aday, kanıt değil)

Plan: PLAN.md (294df844). Araç `tools/alt_program.py`; ham `alt_program.json`. 13 altcoin, P3-BASE seçim oynaklığına risk eşitli, taker 10 bps
(karma 6 bps satırları JSON'da; hepsinde biraz daha iyi, sıralama aynı).

| kural | seçim yıllık % / Sharpe / DD | son 11 ay % / Sharpe / DD | en iyi 5 gün hariç | son 3 ay | P3 ile korelasyon | P3'ten bağımsız alfa (seçim) t | coin+ |
|---|---|---|---|---|---|---|---|
| A1 BTC sinyali × yaygınlık | 36.6 / 1.10 / −34.7 | 55.4 / 1.59 / −15.6 | +4.8 | +25.8 | 0.66 | 0.42 | %92 |
| A2 kendi, sıkı + piyasa onayı | 26.4 / 0.87 / −37.4 | 16.6 / 1.06 / −10.4 | −7.8 | +5.6 | 0.42 | 0.59 | %92 |
| **A3 sıkı iki onay (BTC + kendi)** | **44.1 / 1.26 / −22.2** | 25.9 / 1.33 / −11.9 | −2.8 | +9.7 | 0.53 | **1.12** | %92 |
| A4 Bybit onayı | 30.1 / 0.96 / −40.3 | 17.2 / 0.87 / −14.0 | −10.8 | −5.6 | 0.34 | 0.99 | %77 |
| A5 A1 + oynaklık ağırlığı | 34.6 / 1.06 / −35.5 | 55.2 / 1.66 / −14.4 | +5.4 | +23.5 | 0.66 | 0.32 | %100 |
| A6 aylık sinyal seçimi × yaygınlık | 31.7 / 0.99 / −46.5 | 72.9 / 1.62 / −18.0 | +1.9 | +16.3 | 0.42 | 0.84 | %77 |
| **COMBO (6 kural, eşit risk)** | 46.8 / 1.32 / −33.2 | 53.5 / **1.79** / −12.3 | +7.0 | +15.7 | 0.64 | 1.00 | — |
| P3 (karşılaştırma) | 51.8 / 1.42 / −25.3 | 52.1 / 1.42 / −17.8 | +0.8 | +4.4 | — | — | — |
| **P3 + COMBO 50/50** | 56.5 / **1.51** / −30.6 (Calmar 1.85) | 60.1 / **1.68** / −15.9 | — | +11.0 | — | — | — |

## Önceden yazılı karar
"Altcoin bacağı olur" (seçim Sharpe ≥ 1.0 + P3'ten bağımsız alfa t ≥ 1.65 + coinlerin ≥ %60'ı pozitif): **hiçbir kural ve COMBO geçmedi.**
Geçemeyen şart her yerde aynı: P3'ten bağımsız alfa (t 0.3–1.3). Coin tutarlılığı iyi (A1/A3/A5'te 13 coinin 12–13'ü seçimde pozitif).

## Okuma
- Altcoinlerde kalabalık sinyali coin bazında tutarlı çalışıyor ama ürettiği getirinin büyük kısmı P3'ün zaten aldığı bahis (korelasyon 0.4–0.7).
- En iyi tek kural A3 (BTC ve coinin kendi kalabalığı birlikte aşırıyken): seçimde en yüksek Sharpe (1.26), en küçük düşüş (−22%), en yüksek bağımsız alfa
  (t 1.1) — ama eşik altında.
- Kurallar arası korelasyon düşük (0.26–0.74) → bileşik daha düzgün: COMBO son 11 ayda Sharpe 1.79, DD −12%.
- P3 ile 50/50 birleşim iki dönemde de Sharpe'ı artırıyor (1.42 → 1.51 seçim, 1.42 → 1.68 son 11 ay) ama seçim düşüşü derinleşiyor (−25 → −31) ve Calmar düşüyor
  (2.05 → 1.85). Yani altcoin bacağı çeşitlendirme katıyor, yeni bir kenar kanıtlamıyor.

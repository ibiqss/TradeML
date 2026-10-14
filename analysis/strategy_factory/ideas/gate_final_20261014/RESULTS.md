# Kapı sistemi son refaktör — sonuçlar (2026-10-14; yalnız sentetik, kapılar)

Plan: PLAN.md (commit 7f6eb456). Ham: gate_final_study.json (tools/gate_final_study.py, tohum 20261014, 1000 çekiliş, 300 kampanya, 31 dk).
Önceki sentetik sonuçlar (gate_power_study) aynı tohumla birebir yeniden üretildi.

## Tek aile (gerçek Sharpe → oran)
| | 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---:|---:|---:|---:|---:|
| ESKİ keşif (seçim t ≥ 2) | 0.07 | 0.21 | 0.51 | 0.80 | 0.95 |
| ESKİ tam (+ test > 0) | 0.03 | 0.13 | 0.41 | 0.73 | 0.93 |
| ESKİ test kapısının yanlış reddi (t ≥ 2 geçenlerde) | 0.60 | 0.40 | 0.19 | 0.10 | 0.02 |
| YENİ keşif DISCOVERED (NW SE) | 0.50 | 0.67 | 0.88 | 0.97 | 1.00 |
| YENİ doğrulama yanlış red (FAILED / keşfedilen) | 0.20 | 0.08 | 0.03 | 0.00 | 0.00 |
| YENİ tam, 1 yuva, 3 y ileri | 0.015 | 0.12 | 0.38 | 0.71 | 0.89 |
%80 güç için MDE (Sharpe): ESKİ tam 1.69 (yeni veri yok, kampanya hatası kontrolsüz) · YENİ keşif 0.82 · YENİ tam 2 y 1.97, 3 y 1.75, OBF (≤ 3 y) 1.77.

## Kampanyalar (eşit ufuk ve yuva: 2 yuva, Bonferroni, α 0.05; TPR = gerçek tespit)
| senaryo | ESKİ (ileri veri yok) FWER / TPR | ESKİ + aynı teyit 3 y FWER / TPR | YENİ 3 y FWER / TPR | YENİ α 0.01 3 y |
|---|---|---|---|---|
| 20 aile, 0 gerçek, ρ 0.5 | 0.37 / — | 0.003 / — | 0.023 / — | 0.007 / — |
| 20 aile, 1 gerçek, ρ 0.5 | 0.39 / 0.40 | 0.020 / 0.13 | 0.033 / 0.22 | 0.003 / 0.10 |
| 20 aile, 3 gerçek, ρ 0.5 | 0.34 / 0.44 | 0.003 / 0.13 | 0.007 / 0.18 | 0.000 / 0.09 |
| 20 aile, 1 gerçek, ρ 0 | 0.43 / 0.42 | 0.017 / 0.16 | 0.023 / 0.22 | 0.007 / 0.10 |
| 180 deneme, 0 gerçek | 0.12 / — | 0.000 / — | 0.017 / — | 0.000 / — |
| 180 deneme, 1 gerçek | 0.11 / 0.38 | 0.003 / 0.18 | 0.013 / 0.33 | 0.000 / 0.18 |
| 180 deneme, 3 gerçek | 0.14 / 0.41 | 0.000 / 0.18 | 0.000 / 0.24 | 0.000 / 0.13 |
Eşleşmiş FWER'de (α 0.01–0.05 arası doğrusal ara değer): 1 gerçek ρ 0.5'te YENİ ≈ 0.165 / ESKİ+teyit 0.13; ρ 0'da 0.18 / 0.16; 180 denemede 0.22 / 0.18;
3 gerçek 20 ailede ≈ eşit (0.13 / 0.13). Kazanç küçük ama tutarlı, tek istisna 3 gerçekli 20 aile.
ESKİ kapı ileri veri olmadan FWER 0.05'e eşlenirse (τ ≈ 2.5–3): TPR ≈ 0.15 (1 gerçek ρ 0.5).

Teyit politikaları (20 aile, 1 gerçek, ρ 0.5, 3 y): 1 yuva 0.22 · 2 yuva Bonferroni 0.22 · Holm 0.22 · 5 yuva 0.18 · O'Brien-Fleming 0.21
(ortalama teyit anı 2.6 y) · Pocock 0.18 (2.0 y). Ufuk: 1 y 0.12 → 2 y 0.16 → 3 y 0.22. Doğrulama: katı (SUPPORTED) 2 y 0.10, "başarısız değil"
0.16, doğrulamasız 3 y 0.23 (FWER benzer) — doğrulama gücü azaltmıyor ama ek koruma da çok küçük.

Sıralama (ilk K'da gerçek, 20 aile 1 gerçek): alt sınır 0.47 / 0.70 / 0.79 / 0.89 (K 1/3/5/10); z 0.47 / 0.68 / 0.75 / 0.89; ham ortalama 0.46 / 0.65 / 0.78 / 0.90;
eski iid t 0.45 / 0.66 / 0.76 / 0.89. 180 denemede ilk 5: 0.78 (alt sınır). Kurallar arası fark küçük; ilk 5 bütçesi gerçeği ~%20 kaçırıyor.

## Kümelenmiş nadir olaylar (~43 olay, ~29 bağımsız küme)
Naif t, küme t'sini ~1.24 kat abartıyor. Null'da yanlış DISCOVERED: küme SE 0.18, naif 0.23.
| kenar bps | ESKİ combo kuralı | ESKİ ≥ 100 işlem | YENİ keşif (küme SE) | YENİ korunan | YENİ tam 2 y |
|---|---:|---:|---:|---:|---:|
| 100 | 0.08 | 0 | 0.46 | 0.79 | 0.09 |
| 200 | 0.29 | 0 | 0.75 | 0.94 | 0.29 |
| 400 | 0.66 | 0 | 0.96 | 1.00 | 0.72 |

## Okuma
Yeni sistem gerçek adayları keşifte ve doğrulamada çok daha az kaybediyor (Sharpe 1'de keşif 0.51 → 0.88, doğrulama yanlış reddi 0.19 → 0.03)
ve kampanya yanlış kabulünü 0.34–0.43'ten ≤ 0.04'e indiriyor. Eşit ufuk, eşit yuva ve eşleşmiş FWER'de nihai gerçek tespit eskiye göre
0 ile +0.07 puan arası daha iyi (180 denemede 3 gerçek: 0.24 / 0.18, ikisi de FWER 0). Nihai gücü belirleyen ileri veri uzunluğu: Sharpe 1 için 3 yılda bile ~0.2–0.4.

# C — CROWD_MA200'e zamanla daralan stop — sonuç (2026-10-15; görülmüş tarih)

Plan: PLAN_C_timestop.md (581615ae). Araç `tools/crowd_timestop.py`; ham `crowd_timestop.json`. 5m yol, BTC/ETH/SOL, risk eşitli.

| ayar | stop oranı | stop sonrası kaçırılan (bps) | seçim yıllık % / Sharpe / DD / Calmar | son 11 ay % / Sharpe / DD | son 3 ay |
|---|---|---|---|---|---|
| stopsuz | — | — | 50.6 / 1.38 / −25.4 / 1.99 | 51.8 / 1.40 / −19.4 | 4.5 |
| sabit 2σ | %4.9 | −7 | 51.9 / 1.40 / −23.5 / 2.21 | 46.7 / 1.30 / −17.1 | 0.5 |
| daralan 2σ → 1σ | %18.5 | +23 | 28.5 / 0.91 / −30.7 / 0.93 | 37.6 / 1.12 / −17.7 | −0.5 |
| daralan 2σ → 0 | %58.2 | +10 | 15.1 / 0.58 / −31.7 / 0.48 | −1.2 / 0.13 / −25.7 | −3.2 |

Karar: daralan stoplar geçmedi — getiriyi yarıya / üçte bire indiriyor, düşüşü büyütüyor; stop sonrası pozisyon kalsaydı ortalamada kazanacaktı
(kaçırılan +10 … +23 bps). Sabit 2σ stop ölçütü sınırda geçiyor (seçim Calmar 1.99 → 2.21, son 11 ay Sharpe 1.40 → 1.30 = tam tolerans sınırı),
ama son 11 ay ve son 3 ayda getiriyi düşürüyor; crowd_risk_20261013'teki 1.5×ATR sonucuyla aynı: etkisi küçük. Yalnız felaket sigortası olarak anlamlı.

# B — CROWD_MA200 hacim saatiyle — sonuç (2026-10-15; görülmüş tarih)

Plan: PLAN.md bölüm B (bb5344d4). Araç `tools/crowd_volclock.py`; ham `crowd_volclock.json`. 5m motoru günlük saatte saatlik motorla uyumlu
(günlük getiri korelasyonu 0.966; seçim 50.6 / 1.38 vs saatlik 51.8 / 1.42 — fark funding/maliyet zamanlamasının 5m çözünürlüğünden).

| saat | karar/gün | seçim yıllık % / Sharpe / DD / Calmar | son 11 ay % / Sharpe / DD | son 3 ay |
|---|---|---|---|---|
| günlük (00:00) | 1.0 | 50.6 / 1.38 / −25.4 / 1.99 | 51.8 / 1.40 / −19.4 | 4.5 |
| hacim k=1 | 1.11 | 47.1 / 1.31 / −35.0 / 1.35 | 61.6 / 1.66 / −16.1 | 7.2 |
| hacim k=2 | 2.21 | 50.1 / 1.37 / −31.3 / 1.60 | 41.3 / 1.26 / −20.7 | 1.6 |

Karar: ikisi de geçmedi (seçimde Calmar ve Sharpe günlükten kötü). Hacim saati seçimde düşüşü derinleştiriyor; son 11 aydaki iyileşme k=1'de var,
k=2'de yok → tutarlı değil. Hacmin yararı karar zamanında değil, boyutta (crowd_sizing S_VOL).

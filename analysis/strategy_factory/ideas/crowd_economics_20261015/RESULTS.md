# CROWD kenarından daha fazla ekonomik getiri — sonuçlar (2026-10-15; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit 4c040ff7). Araç `tools/crowd_economics.py`; ham `crowd_economics.json`. Kontrol: P3|taker|none|ew önceki P3-BASE'i
birebir veriyor (51.8 / 1.42 / −25.3). Hepsi P3-BASE seçim oynaklığına risk eşitli; "@%20 oynaklık" = yıllık %20 oynaklık hedefinde yıllık getiri.

| ayar (evren / maliyet / işlem kuralı / ağırlık) | seçim yıllık % / Sharpe / DD / Calmar | devir/yıl | son 11 ay % / Sharpe / DD | son 3 ay | @%20 oynaklık seçim / son 11 ay |
|---|---|---|---|---|---|
| P3 / taker / — / eşit (bugün) | 51.8 / 1.42 / −25.3 / 2.05 | 68 | +52.1 / 1.42 / −17.8 | +4.4 | 30.3 / 30.6 |
| **P3 / maker / — / eşit** | **58.9 / 1.56 / −22.8 / 2.59** | 68 | **+59.0 / 1.55 / −17.0** | +5.6 | **33.9 / 34.1** |
| P3 / maker / — / ters-oynaklık | 52.0 / 1.42 / −24.4 / 2.13 | 68 | +61.0 / 1.53 / −18.7 | +6.7 | 30.3 / 35.3 |
| P3 / maker / histerezis / eşit | 54.7 / 1.48 / −25.4 / 2.16 | 56 | +43.5 / 1.29 / −18.6 | +3.9 | 31.8 / 25.9 |
| P3 / maker / en az 3 gün / eşit | 41.8 / 1.21 / −33.8 / 1.23 | 49 | +46.9 / 1.33 / −19.8 | +4.3 | 25.0 / 27.8 |
| L4 / maker / — / ters-oynaklık | 51.6 / 1.42 / −31.2 / 1.65 | 72 | +40.0 / 1.48 / −13.2 | +12.0 | 30.2 / 23.4 |
| L4 / maker / histerezis / ters-oynaklık | 58.3 / 1.55 / −28.4 / 2.05 | 59 | +34.7 / 1.38 / −15.3 | +12.2 | 33.6 / 20.5 |
(taker satırlarının tamamı JSON'da; her kaldıraç taker'da da aynı yönde.)

## Önceden yazılı karar
"İşe yarıyor" (seçimde Calmar ve Sharpe P3'ten iyi + son 11 ayda Sharpe kötüleşmiyor): **yalnız L1 maker yürütme** (P3|maker|none|ew).
- L1 maker: aynı risk ve aynı kararlarla seçimde yıllık +7 puan, son 11 ayda +7 puan; Sharpe 1.42 → 1.55. Dolum modeli muhafazakâr
  (1 bps geçiş, dolmazsa 60. dakikada taker + kayma).
- L2 histerezis / en az 3 gün: işlem devrini %18–27 düşürüyor ama getiriyi daha çok düşürüyor; kenar günlük kararda yaşıyor.
- L3 ters-oynaklık ağırlık: P3'te kötü (en oynak coin SOL aynı zamanda en iyi kenar).
- L4 dinamik evren: seçimde P3'ten zayıf; son 3 ayda en iyi (+12%) ama tek başına izlenecek aday, kanıt değil.

# F1'in mantıksal boşlukları — ne denendi, doğru soruyla mı? (2026-11-20, tarama notu, yeni test yok)

F1 zinciri: yığılma (F1 görüyor) → kırılganlık → kıvılcım → zincirleme tasfiye → kâr (birkaç büyük gün).

| boşluk | ilgili çalışma | nasıl soruldu | sonuç | bağlam doğru muydu |
|---|---|---|---|---|
| Kalabalık haklı mı: karşısında gerçek (spot) para var mı | crowd_risk_20261015 RESULTS_c3_layer (L1) | F1 katmanı: spot alıcı F1 yönünde ve perp karşı → ×1.5, ters → ×0.5 | her yıl ve iki yarıda M'nin üstünde, şans p 0.036, ama +0.02/+0.04 Sharpe (+0.05 barı altı), günlerin ~%1'inde aktif | **Evet, doğru soru.** Ölçü çok dar (iki z ≥ 1 aynı anda), nadiren tetikleniyor |
| ETF akışı | agent_flow_20261013 F3/F6, new_data_20261012 N4, forced_flow Z2 | tek başına yön sinyali / uzlaşma saati | RED | **Hayır**: F1 katmanı olarak ("kalabalığın karşısında ETF alımı var mı") hiç sorulmadı |
| Coinbase primi (ABD spot talebi) | agent_flow_20261013 | tek başına / bileşik skor | RED | **Hayır**, F1 katmanı olarak sorulmadı |
| Stablecoin arzı (dış para) | money_flow STAB, agent_flow | bağımsız strateji filtresi | RED | **Hayır**, F1 katmanı olarak sorulmadı |
| Kurumsal konum (CFTC varlık yöneticileri, kaldıraçlı fonlar) | newdata2_sizing CFTC_AM / CFTC_LEV | F1 boy katmanı | RED (haftalık, gecikmeli) | Kısmen: doğru soru, kaba veri |
| Fiyatı takip eden kalabalık (artık) | facts_20261031 Olgu 1; small_capital_20261109 RESID | nedensel artık F1 sinyali | 1.71, DD daha iyi (−22 → −18) ama getiri/testte geride, benimsenmedi | Evet, doğru soruldu; sonuç zayıf |
| Yön asimetrisi | crowd_risk anatomy (yalnız long / yalnız short), critique_20261109, hl_positions | ayrı defterler | bacaklar rejime göre sırayla kazanıyor (boğa long, ayı short); F1 MA200 boyutuyla bunu kısmen kullanıyor | Kısmen: "kalabalık short = olağandan az long" anlamı (karşı taraf yok) ayrıca sorulmadı |
| Kişi değil para (pozisyon büyüklüğü) | crowd_counterparty_20261111 S1 | betimleyici | büyük hesaplarda ortalama pozisyon %92 F1 tarafında; kalabalık tarafına geçince −27 bps (q 0.25) | Hipotez; kural olarak test edilmedi |
| Kırılganlık / kıvılcım / tasfiye | f1_fuel, f1_marketwide, hl_cohorts, hl_positions S3, f1_fund_oi, hacim alarmı | F1 katmanı | hepsi RED | Evet; bu verilerde görünmüyor |

Açık ve doğru bağlamda sorulmamış tek aile: **"kalabalığın karşısında gerçek para akışı var mı"** — ETF akışı, Coinbase primi, stablecoin
girişi, spot taker akışı birlikte, F1 katmanı olarak. C3 L1 aynı soruyu dar bir ölçüyle sordu ve tutarlı ama küçük bir iz buldu (p 0.036).

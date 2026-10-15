# Coin bazında kural seçimi önceden yapılabilir mi — ön kayıt (2026-10-15, sonuçlardan önce)

Kullanıcı fikri: altcoinlerin her birinin dünyası farklı; her coinde aynı kural çalışmak zorunda değil. Soru: bir coinde geçmişte en iyi çalışan
kural, gelecekte de o coinde iyi çalışıyor mu (seçim önceden yapılabilir mi)? Araç `tools/alt_coin_specific.py`; alt_program ile aynı veri ve motor
(13 altcoin, taker 10 bps, coin başına 1/13, funding).

## Kural menüsü (coin başına 7; alt_program tanımları)
OWN (kendi CROWD_MA200), BTC (BTCSIG_BTCREG), A1 (BTC × yaygınlık), A2, A3, A4, OWN_BR (kendi × yaygınlık).

## 1 — Kalıcılık
Her coin × kural için seçim (2022-03 → 2025-10) ve son 11 ay (2025-11 → 2026-10-14) Sharpe'ı. (a) Coin içinde 7 kuralın iki dönemdeki Sharpe sıralaması
Spearman korelasyonu, coinlerin ortalaması ve kaç coinde > 0; (b) her coinin seçimdeki en iyi kuralının son 11 aydaki Sharpe'ı, o coinin 7 kuralının
son 11 ay medyanıyla karşılaştırılır (kaç coinde üstte). Permütasyon: kural etiketleri coin içinde karıştırılarak (10 000) ortalama Spearman p.

## 2 — İleriye kayan seçim (walk-forward)
Her 6 ayda bir (2023-09-01, 2024-03-01, … 2026-09-01), her coin için son 18 ayın günlük net getirisinden 7 kuralın Sharpe'ı; en yükseği ≥ 0.7 ise o kural
sonraki 6 ay işlenir, değilse coin düz. Sepet: seçilen coinler, coin başına 1/13. Dönemler birleştirilir → 2023-09 → 2026-10-14 önceden-seçilmiş eğri.
Karşılaştırma (aynı dönem, P3-BASE seçim oynaklığına değil, kendi aralarında eşit oynaklığa ölçekli): WF_PICK vs A3 (herkese aynı), COMBO-benzeri
(7 kuralın eşit ağırlıklı ortalaması, herkese aynı), RANDOM (her dönem her coine rastgele kural; 1000 çekiliş, aynı ≥ 0.7 kapısı olmadan) ortalaması.
Karar: coin bazlı seçim "değerli" = WF_PICK Sharpe'ı hem A3'ten hem 7-kural ortalamasından yüksek VE RANDOM dağılımının %90'ından yüksek
VE kalıcılık ortalama Spearman > 0 (p ≤ 0.10).

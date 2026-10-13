# Borsalar arası kalabalık sinyali (Bybit) — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (önceden yazıldı, değişmedi). Veri: data/snapshots/crowd_xex_bybit_20261013 (Bybit /v5/market/account-ratio, 1h,
2022-01-01 → 2026-10-13, coin başına 41 923 satır, manifest sha256). Araç `tools/agent_crowd_xex_study.py`; ham bybit_run/crowd_xex_study.json.
Seçim 2022-03 → 2025-10, test son 11 ay, son 3 ay. Toplam % / Sharpe / maks DD / işlem.

| varyant | seçim | test (son 11 ay) | son 3 ay |
|---|---|---|---|
| BASE — CROWD_MA200 (Binance) | +364 / 1.42 / −25.3 / 488 | +51.4 / 1.41 / −17.8 / 122 | +2.7 |
| XA — aynı kural, yalnız Bybit | +155 / 0.93 / −29.3 / 430 | +62.0 / 1.60 / −16.8 / 91 | +12.4 |
| XC — Binance + Bybit ortak z | +342 / 1.36 / −23.8 / 450 | +54.6 / 1.47 / −16.8 / 110 | +5.3 |
| XF — ikisi aynı yönde aşırıysa işlem | +187 / 1.13 / −20.5 / 427 | +65.6 / 1.83 / −13.5 / 93 | +8.6 |
Korelasyon (BASE ile, seçim / test): XA 0.79 / 0.86, XC 0.91 / 0.95, XF 0.88 / 0.93. Taraf uyumu (biri işlemdeyken) %65.

Önceden sabit karar: hiçbir varyant seçimde "Sharpe ≥ BASE + 0.10 ve DD daha kötü değil" şartını sağlamadı → sinyal "güçlendirildi" denemez
(seçilen varyant yok). Ama **XA seçimde pozitif ve Sharpe ≥ 0.7 → kalabalık etkisi Binance'e özgü değil** (Bybit hesap oranıyla bağımsız
olarak da çalışıyor). XF testte en iyi (Sharpe 1.83, DD −13.5) ama seçimde tabandan zayıf olduğu için seçilemez; forward'da izlenebilir.

# A — Büyük tasfiye sonrası toparlanma (COIN-M gerçek kayıtları) — sonuç (2026-10-15; görülmüş tarih)

Plan: PLAN.md bölüm A (bb5344d4). Araç `tools/liq_rebound.py`; ham `liq_rebound.json`. Dönem 2023-06-25 → 2024-10-14.
Olay (z > 3, 24 saat ayrım): long tasfiyesi 307 (BTC 112, ETH 93, SOL 102), short tasfiyesi 253.

LONG (long tasfiyesinden sonra): karar başı net (bps) / kontrol (aynı coin, aynı ay rastgele saat) / p
| giriş | 4 s | 24 s | 72 s |
|---|---|---|---|
| E0 piyasa, hemen | −19 / −14 / 0.72 | +8 / +15 / 0.63 | +59 / +89 / 0.82 |
| E1 piyasa, 1 saat sonra | −21 / −14 / 0.83 | +10 / +15 / 0.60 | +69 / +87 / 0.70 |
| E2 limit %0.5 aşağıda, 6 saat (233/307 doldu) | +4 / −5 / 0.24 | +35 / +30 / 0.43 | +111 / +106 / 0.46 |
SHORT (short tasfiyesinden sonra, ayna): bütün hücreler negatif (−22 … −172 bps), kontrol de negatif.

Karar: umut verici hücre yok (Holm). Tasfiye sonrası LONG'ların kazancı, aynı aylarda rastgele saatte açılan LONG'ların kazancıyla aynı
→ toparlanma değil, 2023-24 boğa piyasasının genel yükselişi. Limit girişin (E2) avantajı da kontrolde aynen var (dolum seçimi).
Uyarılar: COIN-M küçük piyasa (USD-M vekili); kayıt olmayan saat 0 kabul edildi; tek boğa dönemi.

# Borsalar arası funding arbitrajı ve CROWD'u başka borsada işlemek — ön kayıt (2026-10-17, sonuçlardan önce)

Araç `tools/xex_funding.py`. Funding: Binance (refresh_20261014, saatlik atfedilmiş), Bybit (newdata_20261014, 8 saatlik, 2022+),
Hyperliquid (newdata2_20261016, saatlik, 2023-05+). Fiyat: Binance perp (diğer borsaların fiyat geçmişi yok → baz riski modellenmiyor; sınırlama
olarak raporlanır). BTC/ETH/SOL.

## 1 — Funding arbitrajı (bağımsız edge adayı, piyasa nötr)
Çiftler: Binance–Hyperliquid, Binance–Bybit. Her gün 00:00 UTC: D = son 24 saat funding toplamı (diğer − Binance). D > c → diğerinde short,
Binance'te long (eşit notional); D < −c → tersi; pozisyondayken |D| ≥ c/2 sürdükçe tutulur (histerezis), yoksa kapanır. Getiri = sonraki
24 saatte short bacağın aldığı − long bacağın ödediği funding − maliyet. Sermaye = bir bacağın notional'ı (her bacak %50 teminat varsayımı).
c (yıllık fark eşiği) ∈ {%10, %20, %40}. Maliyet: taker 10 bps/bacak/taraf (açılış 2 bacak, kapanış 2 bacak, ters çevirme 4 bacak) ve ayrıca
maker senaryosu 2 bps. Coinler eşit ağırlık.
Dönemler: seçim = (çiftin ilk verisi, en erken 2022-03) → 2025-10, yarıları ortadan bölünür; test 2025-11 → 2026-10-14.
Kabul (çift başına, taker maliyet): bir c seçimde Sharpe ≥ 1.0, iki yarı pozitif, seçimde yıllık net getiri ≥ %5, test getirisi > 0, CROWD P3 ile
seçim korelasyonu < 0.3. c, seçim Sharpe'ına göre seçilir; testte yalnız o c raporlanır (ızgara tamamı da gösterilir).

## 2 — CROWD'u başka borsada işlemek (betimleyici)
P3 limit emirli CROWD aynı kararlar ve Binance fiyatıyla, funding bacağı Binance yerine Bybit ya da Hyperliquid (aynı tarih aralığı).
Rapor: seçim / son 11 ay toplam getiri ve Sharpe farkı. Kabul kuralı yok.

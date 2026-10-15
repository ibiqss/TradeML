# Token kilit açılımları (unlock) — ön kayıt (2026-10-15, sonuçlardan önce)

Hipotez: büyük kilit açılımlarından önce/sonra arz baskısı → coin BTC'ye göre geride kalır. Altcoinlere özgü, kalabalıktan bağımsız bir bilgi.
Veri: DefiLlama açık veri kopyası `https://defillama-datasets.llama.fi/emissions/<slug>` (belgelenmiş vesting takvimleri; bugünkü sürüm — geçmişte
sonradan düzeltilmiş olabilir, takvimler genelde önceden duyurulur) → data/snapshots/unlocks_20261015/ (ham JSON + manifest sha256).
Coinler (belgelenmiş ≥ 50 olay ve Binance USD-M fiyatı olan): LINK (chainlink), AVAX (avalanche), SUI (sui-foundation), ARB (arbitrum-foundation),
APT (aptos), OP (optimism-foundation). Fiyat: xcoins14_20261015 / xcoins_20261013 / xcoinsC_20261015 1h; BTC refresh_20261014.
Araç `tools/token_unlocks.py`.

## Olay
Gün T (UTC): o gün belgelenmiş yeni açılan token ≥ T−1'deki toplam açılmış miktarın %1'i (ana); %0.5 (ikincil). 14 gün içindeki sonraki olaylar
birleştirilir (ilki kalır). T, coinin fiyat verisinin başlangıcından en az 60 gün sonra ve 2026-10-04'ten önce.

## Ölçüm
- Anormal getiri: coin günlük getirisi − β × BTC günlük getirisi (β: T−70 … T−11 arası 60 günlük OLS).
- Kümülatif anormal getiri pencereleri: [T−10, T−1], [T−5, T−1], [T, T+5], [T, T+10].
- İşlem kuralı (sabit): T−7 kapanışında coin short + β × BTC long, T+3 kapanışında kapat; maliyet 4 bacak × 10 bps; funding yok sayılır (not).
- Kontrol: aynı coinde rastgele günler (olay günleri hariç), aynı kural, 5000 çekiliş → p (kontrol ortalaması ≥ gerçek).
- Karar: olay ≥ 30 VE işlem ortalaması net > 0 VE p ≤ 0.05 VE 6 coinin ≥ 4'ünde ortalama > 0 → "umut verici" (ana eşik %1). İkincil eşik betimleyici.

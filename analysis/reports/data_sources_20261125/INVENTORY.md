# Veri kaynağı envanteri — yeni bağımsız bacaklar için (2026-11-25)

Amaç: sepete yeni ve F1'den bağımsız bacaklar eklemek (kullanıcı hedefi, 2026-11-25). Yöntem: `analysis/reports/**/RESULTS*` hükümleri,
`data/snapshots/` içeriği. Her kaynak için hangi mekanizmanın, hangi evrende ve **hangi rolde** (F1 katmanı mı, bağımsız bacak mı) test
edildiğine bakıldı. Kelime araması + hüküm satırları; ayrıntı için ilgili rapor okunmalı.

## Ana bulgu
Yeni veri kaynaklarının neredeyse hepsi **F1'e katman / filtre / boyut çarpanı** olarak ya da **yalnız BTC/ETH/SOL'de günlük yön** sinyali
olarak test edilmiş. "F1'i iyileştiriyor mu?" sorusu çoğunlukla hayır çıktı. Ama bu, kaynağın **kendi başına ve altcoin kesitinde bir bacak**
olup olmadığını söylemiyor. EFS (funding yalnız BTC/ETH/SOL'de → yanlış evren) ve kilit açılımları (takvim → yeni bilgi) bu açığın örnekleri.

## A. Kullanılmış kaynaklar
| kaynak (snapshot) | test edilen rol / evren | hüküm | açık kalan |
|---|---|---|---|
| Binance fiyat / hacim / funding / L/S (çekirdek) | F1, XSM, C3D, NL, K2C4, new_factors (XS carry, low-vol, CTA) | F1, H canlı/paper; XSM sıfır ağırlık; geri kalanı RED | yeni dönüşüm verimsiz; yalnız **uç değerler + doğru evren** (EFS dersi) |
| Funding uç değerleri (`xcoins*`, `efs_*`) | EFS ödeme saati, 52 alt | 1m denetimden geçti, ileri kayıt yok | tam evren (delist dahil) + ölçülen maliyet; paper kaydedici |
| Token kilit açılımları (DefiLlama, `unlocks_*`) | olay short'u, 71 + 10 + 6 alt | PAPER-İZLEME (P1_PRE), boyutlama posthoc | **takvimi önceden kilitleyen paper kaydedici** |
| Yeni listelemeler (`listings_20261122`) | NL short | RED (stop kayması) | — |
| Likidasyonlar (`cryptohftdata*`, `liq_5m`) | kaskad dönüşü, BTC/ETH/SOL | 0/5 RED (VIP maker oyunu) | altcoin likidasyonu yalnız 2025-06'dan beri |
| Açık pozisyon (OI) | F1 teyidi, trapped side, money flow, C4 | hepsi RED | — |
| Deribit opsiyon tam veri (`deribit_options_full`) | akış / skew / VRP / gamma, straddle, opsiyon satışı | hepsi RED | — (BTC/ETH dışında opsiyon yok) |
| Hyperliquid hesap pozisyonları (`hydromancer*`) | kohort / alt kalabalık | alt kalabalık RED; **ileri test bekliyor (bakılmadı)** | Reservoir ileri testi |
| Bybit / OKX (`crowd_xex*`) | CROWD başka borsada, funding arbitrajı | arbitraj 2024 sonrası kapalı | — |
| Coinbase primi (`newdata_20261014/coinbase`) | F1 katmanı ("gerçek para kalabalığın yanında") | RED | **bağımsız bacak olarak denenmedi** |
| ETF akışları (`newdata_20261014/etf`) | F1 katmanı, ETF sonrası dönüş (BTC) | RED; dönüş 2024–25'te vardı, son 11 ay yok | alt ETF'leri (SOL, XRP, DOGE…) 2025–26'da yeni; olay olarak denenmedi |
| Stablecoin arzı (`newdata_20261014/stablecoins`) | rejim bacağı (büyüme > 0 → long) | Sharpe 0.32, katkı +0.03 | zincir bazında / borsaya akış olarak denenmedi |
| Zincir üstü BTC (`newdata2/onchain`: ücret, tx, adres) | F1 boyut çarpanı | OC_FEES kabul (15'te 1, posthoc) → paper adayı, kurulmadı | — |
| CFTC COT / CME (`newdata2/cftc`, `us_markets`) | F1 boyut çarpanı | RED | haftalık bağımsız yön bacağı olarak denenmedi |
| Binance COIN-M (`newdata2/binance_cm`) | F1 boyut | RED | — |
| FRED makro, Net Fed likiditesi | günlük yön, F1 filtresi | RED (2022–25 vardı, son 11 ay ters) | — |
| Wikipedia ilgisi | F1 katmanı, günlük yön | RED (ters yön) | — |
| Upbit / Kore primi (`newdata3/upbit`) | F1 katmanı (BTC/ETH/SOL) | RED | **Upbit listeleme / alt prim olayı denenmedi** |
| Bitfinex marjin | F1 katmanı | RED | — |
| Korku-açgözlülük (`fng`) | opsiyon / F1 bağlamı | RED | — |
| ABD piyasaları (CBOE, FINRA, Yahoo) | makro bağlam | RED | — |

## B. Hiç dokunulmamış ücretsiz kaynaklar (aday mekanizmalar)
| kaynak | mekanizma (bağımsız bacak) | evren / ufuk | not |
|---|---|---|---|
| **Binance duyuruları** (listeleme, delist, izleme etiketi, launchpool, kaldıraç değişikliği) | delist / izleme etiketi duyurusundan sonra satış baskısı; launchpool arz baskısı | alt, olay, 1–14 gün | duyuru zamanı geçmişte API'den alınabilir mi kontrol edilmeli; kilit açılımı ile aynı olay ailesi |
| **Upbit / Bithumb KRW listelemesi** | Kore borsasında listeleme → Binance perp'inde talep şoku | alt, olay, saatler–günler | Upbit duyuru geçmişi + Binance 1h/1m; ünlü bir etki, aşırı kalabalık olabilir |
| **DefiLlama TVL / protokol geliri / ücret** | temel değer momentumu: gelir veya TVL büyüyen protokol vs fiyat (kesitsel) | DeFi altcoinleri, haftalık | ücretsiz API; F1 ile bağımsız olması beklenir |
| **DefiLlama stablecoin zincir akışları** | bir zincire stablecoin girişi → o zincirin token'ında talep | L1 token'ları (SOL, AVAX, SUI…), haftalık | basım değil, zincirler arası dağılım |
| **Token geri alım / yakım** (DefiLlama "holders revenue") | sürekli alım baskısı | alt, haftalık | DefiLlama'da var; kapsamı kontrol edilmeli |
| **GitHub geliştirici aktivitesi** | uzun vadeli temel; kripto için zayıf beklenti | alt, aylık | düşük öncelik |
| **Alt ETF onayları / başvuruları** (SEC takvimi) | onay ya da karar tarihi etrafında olay | ETF'li alt'lar | olay sayısı az; düşük öncelik |

## C. Öncelik önerisi
1. **Olay ailesi:** Binance delist / izleme etiketi ve Upbit listelemeleri. Kilit açılımıyla aynı yapı (takvim + olay penceresi), aynı araç
   altyapısı yeniden kullanılır, bilgi kaynağı F1'den tamamen bağımsız.
2. **DefiLlama gelir / TVL momentumu:** kesitsel, haftalık; XSM altyapısı (evren, maliyet, PBO, ızgara dersleri) hazır.
3. **İleri saat:** kilit açılımı ve EFS kaydedicileri, yeni fikirlerden bağımsız olarak önce kurulmalı (kanıt zamanla birikiyor).

Her biri için kural: plan commit'lenir, geniş ve delist dahil evren, ölçülen maliyet, PBO / eşik platosu, F1 korelasyonu, sepete küçük
ağırlıkla katkı ve son 2–3 yılın tutarlılığı.

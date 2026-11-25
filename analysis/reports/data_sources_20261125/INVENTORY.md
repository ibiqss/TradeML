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
| Coinbase primi (`newdata_20261014/coinbase`) | F1 katmanı; ayrıca tek başına olay (N1, BTC/ETH/SOL, `new_data_screen.py`) | RED | alt kesiti 2026-11-25'te RED |
| ETF akışları (`newdata_20261014/etf`) | F1 katmanı; tek başına olay (N4) | RED; dönüş 2024–25'te vardı, son 11 ay yok | alt ETF'leri (SOL, XRP, DOGE…) 2025–26'da yeni; olay olarak denenmedi |
| Stablecoin arzı (`newdata_20261014/stablecoins`) | rejim bacağı ve tek başına olay (N3) | Sharpe 0.32, katkı +0.03 | zincir bazında / borsaya akış olarak denenmedi |
| Zincir üstü BTC (`newdata2/onchain`: ücret, tx, adres) | F1 boyut çarpanı | OC_FEES kabul (15'te 1, posthoc) → paper adayı, kurulmadı | — |
| CFTC COT / CME (`newdata2/cftc`, `us_markets`) | F1 boyut çarpanı | RED | haftalık bağımsız yön bacağı olarak denenmedi |
| Binance COIN-M (`newdata2/binance_cm`) | F1 boyut | RED | — |
| FRED makro, Net Fed likiditesi | günlük yön, F1 filtresi | RED (2022–25 vardı, son 11 ay ters) | — |
| Wikipedia ilgisi | F1 katmanı, günlük yön | RED (ters yön) | — |
| Upbit / Kore primi (`newdata3/upbit`) | F1 katmanı ve tek başına karşıt yön (BTC/ETH/SOL, `newdata3_edge.py`) | RED | listeleme olayı 2026-11-25 RED; alt primi koşulmadı |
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

## Düzeltme (2026-11-25, raporlar tek tek kontrol edildi)
Coinbase primi, ETF, stablecoin, DVOL, Bybit (N1–N6, `analysis/strategy_factory/ideas/new_data_20261012/HYPOTHESES.md`), Kore primi,
Bitfinex ve Fed likiditesi (`crowd_risk_20261015/RESULTS_newdata3.md`) **tek başına da denenmiş**. Yalnız F1 boyutu olarak denenmiş olanlar:
newdata2 (`RESULTS_newdata2_sizing.md`): CFTC (kaldıraçlı fonlar ve varlık yöneticileri), Hyperliquid funding ve fark, BTC zincir üstü
(ücret, işlem, adres), COIN-M OI ve taker → `analysis/reports/newdata2_standalone_20261125/`.

## D. Bağımsız bacak olarak bakılacak net alanlar (2026-11-25, kullanıcı kararı)
Kural: hiçbiri F1 katmanı / filtresi / boyut çarpanı olarak test edilmez. Her biri **kendi pozisyonunu açan bir bacak**. Evren, mekanizmanın
büyüklüğünün oluştuğu yer olmalı (EFS dersi). Ölçü: tek başına kapılar + F1 ile korelasyon + sepete küçük ağırlıkla katkı + son 2–3 yıl.
Snapshot kontrolü: Coinbase ve Upbit verimiz **yalnız BTC/ETH/SOL** (`newdata_20261014/coinbase`, `newdata3_*/upbit`). Yani "yanlış evren"
sorunu veride de var.

| # | alan | bacak (kendi pozisyonu) | evren / ufuk | veri (ücretsiz) | not |
|---|---|---|---|---|---|
| 1 | **Kore primi, alt kesiti** | Upbit KRW fiyatı / Binance fiyatı × kur → alt bazında prim; prim uçlarında Binance perp'te fade ya da takip (kesitsel, piyasa nötr) | Upbit KRW'deki ~150 alt, günlük / 4s | Upbit candles API (tüm KRW marketleri), Binance Vision | KRW listeleme dönüşünün sürekli hali; olay sayısı sorunu yok |
| 2 | **Coinbase primi, alt kesiti** | Coinbase USD / Binance USDT fiyat farkı alt bazında → ABD spot talebi olan altlar long, olmayanlar short | Coinbase'te listeli ~80 alt, günlük | Coinbase Exchange candles API | BTC'de F1 katmanı olarak RED; altlarda hiç bakılmadı |
| 3 | **DefiLlama gelir / ücret / TVL momentumu** | protokol geliri ya da TVL büyüyen token long, küçülen short (fiyata göre normalize) | DeFi tokenları ~60, haftalık | DefiLlama API | XSM altyapısı hazır (evren, maliyet, PBO) |
| 4 | **Stablecoin zincir akışı** | bir zincire net stablecoin girişi → o zincirin L1 token'ı long (kesitsel) | SOL, AVAX, SUI, APT, TRX, ARB, OP, NEAR… haftalık | DefiLlama stablecoins/chains | arz bacağı yalnız toplam arzla denenmişti |
| 5 | **Alt ETF akışları** | günlük net akış uçlarında coin long / short | SOL, XRP, DOGE, LINK, LTC, HBAR… (2025–26) | cryptoetf eklentisi | geçmiş kısa; ileri kayıt adayı |
| 6 | **CFTC COT pozisyon uçları** | kaldıraçlı fonların net pozisyon z-skoru uçlarında BTC/ETH haftalık yön | BTC, ETH, haftalık | CFTC (indirilmiş) | F1 boyutu olarak RED; bağımsız denenmedi |
| 7 | **Alt likidasyon kaskadı** | büyük likidasyon dalgası sonrası alt perp'te dönüş | likidasyonu yüksek altlar, saatlik | cryptohftdata (2025-06'dan beri, indirilmiş) | BTC/ETH/SOL'de RED; altlarda kısa geçmiş |
| — | ileri kayıt bekleyenler | delist short STOP30/50, kilit açılımı, EFS, Hyperliquid Reservoir | — | — | geçmişte bakıldı; yalnız ileri veriyle karar |

Öncelik: **1 → 2 → 3** (kesitsel, olay sayısı bol, uzun geçmiş, bilgi kaynağı Binance dışı). 4–7 sonra.

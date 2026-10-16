# TradeBOTU — araştırma devir notu (2026-10-16)

Bu not, yeni bir araştırma ajanının **aynı hataları ve aynı denemeleri tekrarlamadan** devam edebilmesi için yazıldı. Altyapı ayrıntıları
(sunucu, anahtarlar, dosya yolları, commit numaraları) bilinçli olarak dışarıda bırakıldı. Burada olan: hangi soruyu sorduk, nasıl ölçtük,
ne çıktı, neyi kapattık ve neden. Sayılar aksi yazılmadıkça BTC/ETH/SOL için, gerçek maliyet ve gerçek funding dahil, nedensel (o anda
bilinen veriyle) hesaplanmıştır.

---

## 1. Bağlam ve sabit kısıtlar

- **Piyasa:** Binance USD-M perpetual futures, BTC/ETH/SOL (çekirdek). Altcoinler yalnız araştırma/çeşitlendirme amaçlı denendi.
- **Maliyet varsayımı:** taker 10 bps/taraf (5 bps ücret + ~1–5 bps kayma) + gerçekleşen funding. Maker modeli ayrı (bkz. §4.3).
- **Veri başlangıcı:** 2022. Kullanıcı 2022 öncesini bilinçli olarak reddetti (piyasa yapısı / küresel akışlar değişti). 2 yıllık geçmişi olan
  coinler de kabul edilir; illa 2022'den başlamak gerekmez.
- **Kullanıcının önceliği:** *şu anki ve önümüzdeki piyasada* kâr. Her dönemde mükemmel çalışan bir strateji aranmıyor; ama geçmişe
  uydurma (overfit) da istenmiyor. Sonuçlar önce son 11 ay / son 3 ay performansıyla, sonra tüm dönem sağlamlığıyla okunur.
- **Sermaye:** küçük başlangıç (~100–300 $), efektif 1x maruziyet, işlem başı risk önemli. Kaldıraç ayarı ≠ maruziyet.
- **Çalışma biçimi:** kullanıcı makul her mekanizmanın sorulmadan test edilmesini istiyor; sonuç raporlanır. Dış eleştirmenlerden gelen genel
  maddeler çoğunlukla zaten test edilmişti — önce mevcut sonuçlarla eşleştir, yalnız gerçekten denenmemiş ve ucuz olanı test et.
- **Dil:** Türkçe, kısa, rahat.

---

## 2. Metodoloji — bunlar olmadan sonuç sayılmaz

1. **Ön kayıt:** her testte önce PLAN (hipotez, değişkenler, seçim kuralı, kabul kuralı) commit edilir, sonra koşulur, sonra RESULTS yazılır.
   Sonuç görüldükten sonra yapılan her ek analiz açıkça **post-hoc** etiketlenir ve seçim için kullanılmaz.
2. **Dönemler (standart):** seçim 2022-03 → 2025-10; test = son 11 ay (2025-11 → 2026-10-14); son 3 ay ayrıca raporlanır.
   Dikkat: 2023-12 → 2026-10 dönemi eski kayıtlı denemelerde "görülmüş" sayılır; son 11 ay da artık defalarca görüldü → gerçek
   dışı-örnek kanıt yalnız **ileriye dönük (forward/paper)** veriden gelir.
3. **Nedensellik:** karar yalnız o anda bilinen veriyle; giriş bir sonraki barın açılışı (next-open) ya da karar kapanışı + gerçekçi dolum.
   Her kaynağın "bilinme zamanı" ayrı modellenir (ör. Binance metrics create_time + 5 dk; CoinMetrics D günü ~D+2; CFTC salı pozisyonu
   cumartesi; on-chain D → D+1).
4. **Eskimiş değer limiti:** as-of birleştirmede değer sonsuza kadar ileri taşınmaz (ör. 2 saat; günlük seriler 3 gün). Bu hatayı bir kez yaptık
   (OI 11 saat eski taşınıyordu).
5. **Risk eşitlemeli karşılaştırma:** iki varyant aynı yıllık oynaklığa (ya da aynı DD'ye) ölçeklenmeden "daha çok kazandı" denmez. Çoğu
   "iyileştirme" sadece maruziyeti artırıyordu.
6. **Çoklu deneme:** aynı ailede çok varyant denendiyse BH/Holm, deflated Sharpe ya da en azından "N denemede ≥1 şans kabulü" uyarısı.
   Proje genelinde yüzlerce deneme yapıldı; tek bir parlak hücre kanıt değildir.
7. **Şans testleri:** zamanlama gerçek mi diye (a) aynı bağlamda rastgele giriş, (b) karar gecikmesi profili (1/4/12/24 bar gecikmeyle
   sonuç düşmüyorsa edge zamanlama değil maruziyettir), (c) dairesel kaydırma (sinyal serisini kaydırıp sonucun dağılımı).
8. **Beta tuzağı:** long ağırlıklı kitaplarda ham getiri kuralı betayı ödüllendirir; karar kuralı beta-ayarlı olmalı.
9. **Forward defter:** kararlar tespit edildikleri anda, yalnız ekleme ile (append-only) yazılır; sonuçlar PENDING başlar. Gelecek veri
   bekleyen üreticiler (j + H ≥ n) kararları geç ve geriye tarihli gösterir — bu hatayı da yaptık, düzelttik.
10. **Aynı karar üreticisi ve yürütme modeli** araştırmada, backtest motorunda ve forward/paper'da kullanılır; aksi halde araştırma ile motor farklı
    stratejiyi ölçer (yaşandı).

---

## 3. Veri envanteri

### Elde olan (2022 → 2026-10)
| kaynak | içerik | not |
|---|---|---|
| Binance Vision USD-M | 1h/5m kline, 5m metrics (OI, global hesap L/S, top-trader hesap/pozisyon L/S, taker L/S), funding, mark | global hesap L/S oranı 2022-01-01 → 01-19 her coinde boş |
| Binance aggTrades (futures + spot) | 1h agregalar: taker al/sat, büyük işlem (≥10k/50k $) akışı, işlem sayısı | spot 2022'den indiriliyor (~100 GB ham; 2022 BTC spot günleri 40–65 MB, sıfır komisyon dönemi) |
| Binance bookDepth | ±1/±2 % derinlik saatlik | ±0.2 % bandı ~%20 kapsam |
| Binance spot 1h | spot fiyat, spot taker hacmi | spot CVD buradan da çıkar |
| Binance COIN-M (BTC/ETH/SOLUSD_PERP) | OI, taker oranı, 1h kline, funding | **L/S oranları arşivde yalnız 2026-06-30'dan beri** → geçmiş testi yok |
| Bybit / Bitget / Gate / HTX | hesap L/S oranları (borsalar arası kalabalık) | Bybit 1h 2022'den |
| Deribit | DVOL (BTC/ETH), **tam opsiyon işlem geçmişi** (27.7 M işlem, 2022 →) | eski örneklenmiş sürüm günlerin ~%90'ında eksikti |
| Coinbase | BTC/ETH/SOL-USD 1h; USDT/USD | Coinbase primi = X-USD / (Binance X-USDT × USDT/USD) − 1 |
| CoinMetrics community | BTC/ETH borsa giriş/çıkış akışları, MVRV, aktif adres | etiketler geriye dönük (point-in-time değil) |
| blockchain.info | BTC hash rate, işlem sayısı, ücret, mempool, adres, madenci geliri | |
| DefiLlama | stablecoin arzı (USDT/USDC/toplam), token unlock takvimi | ücretsiz API'nin bir kısmı artık ücretli |
| Farside | BTC/ETH spot ETF günlük akışları | BTC 2024-01, ETH 2024-07'den |
| CFTC TFF | CME BTC/ETH (ve mikro) kurumsal/kaldıraçlı fon pozisyonları, haftalık | |
| Hyperliquid | BTC/ETH/SOL saatlik funding | 2023-05'ten |
| alternative.me | Fear & Greed günlük | |
| Makro takvim | FOMC, CPI tarihleri | |
| Altcoin evrenleri | (1) 13 eski altcoin (listeleme yaşına göre seçilmişti — hata), (2) aylık hacim top-15 dinamik evren (memecoin ağırlıklı), (3) **"ciddi" 20 altcoin** | (3): meme/stable/altın değil, Coinbase USD listeli, ≥2 yıl geçmiş, 2 yıllık medyan hacme göre: XRP SUI BNB ADA ZEC ENA LINK AVAX LTC WLD AAVE BCH TAO NEAR FIL UNI DOT ONDO ARB TIA |

### Bulunamayan / ücretli
Likidasyon geçmişi (Coinglass vb. ücretli; Binance arşivi yayın kesti), OKX L/S geçmişi (API boş), Binance BVOL endeksi (arşivde yok),
Tardis/kurumsal opsiyon kitapları, Google Trends (hız limitli), SOL için ücretsiz opsiyon/akış serisi (SOL → BTC eşlemesi kullanıldı).

### Veri tuzakları
- Binance kline anomalileri (2023-11-10, 2024-10-28) aggTrades'ten onarıldı.
- Spot aggTrades zaman damgası 2025'ten itibaren mikro saniye.
- XRP 2022-02 arşivinde 120 saat eksik → REST ile doldurulur.
- Sembol çakışmaları: CoinGecko meme listesinde "XRP" sembollü küçük bir token var — kategori eşleştirmesi **coin kimliğiyle** yapılmalı.
- Ağ: yerel ağ Binance API'yi zaman zaman engelliyor (VPN gerekebiliyor); VPN açıp kapamak açık bağlantıları koparır → indirme betikleri
  kaldığı yerden devam edebilir olmalı.

---

## 4. Altyapı ve ölçüm dersleri (sonuçları değiştiren hatalar)

1. **Stop dolum yanlılığı:** stop'lar bar low/high'ında doluyordu (~16.6 bps/işlem iyimser). 5m yol + gerçek mark ile düzeltildi; stop
   ötesi kayıp 72 → 5 bps.
2. **Pozitif kontrol:** sentetik yerleştirilmiş edge ile boru hattının gücü ölçüldü; 3 coin × 3 yıl ile Sharpe ~1 bir stratejiyi kanıtlamak
   zor: tek aday için 2 yıllık forward'da teyit gücü ~%33, 3 yılda ~%40 (kontrollü yanlış kabulle).
3. **Maker (limit) dolum modeli:** karar kapanışında limit; sonraki 60 dk içindeki 5m barlar fiyatı 1 bp geçerse dolar (2 bps), yoksa
   6 bps + 60. dakika kapanışına kayma ile piyasa emri. Muhafazakâr kabul edildi.
4. **Performans:** pandas DataFrame.attrs her türetilmiş nesnede derin kopyalanıyordu; hücre-hücre okuma 11 saatlik kontrollere yol açtı.
   Sütun bazlı okuma + dondurulmuş (immutable) yapılarla dakikalara indi. Her hızlandırma eski/yeni çıktı özeti (digest) eşitliğiyle doğrulandı.
5. **aggTrades işleme:** thread + pandas obje ayrıştırma GIL'e takılıyordu (~1 MB/s). Süreç havuzu + pyarrow CSV + yalnız 4 sütun okuma
   ile hat hızına (~10 MB/s) çıktı; çıktı eski kodla değer ve tip olarak birebir aynı. 14 işçi 15 GB RAM'i doldurdu → 8 işçi.
6. **Look-ahead tuzakları:** likidasyon haritası / hacim profili ızgaraları tüm serinin min'ine sabitlenmişti; tasfiyelerle eşzamanlı
   korelasyon tahmin değildir.

---

## 5. Strateji denemeleri — kronolojik ve aile bazında

### 5.1 Erken dönem (Eylül – Ekim başı)
- GA (genetik algoritma), kombinasyon ve 15 dakikalık kripto workbench'leri arşive kaldırıldı.
- **Üç referans strateji** (1 LONG + 2 SHORT) sunucuda gözlemde koşturuldu: forward'da 30 işlem −253 bps/işlem → 2026-10-02'de emekliye
  ayrıldı; yürütme tarafı sağlıklıydı (giriş kayması ~+0.7 bps, karar→dolum ~13 sn).
- 14 kayıtlı mekanizma turu (120 deneme; 1h, 3–24h sabit çıkış): edge yok. Neden: stop dolum yanlılığı, 20 bps gidiş-dönüş maliyet
  duvarı, düşük güç (~90 eğitim işlemi), dar arama uzayı.

### 5.2 Bileşen portföyü ve mekanizma taramaları (2026-10-08 → 10-12)
| deneme | sonuç |
|---|---|
| P1 bileşen portföyü (trend LONG/SHORT + şok-sonrası toparlanma LONG), kayıtlı | NOT_SUPPORTED: Sharpe 0.56, t 0.94; kârın tamamı trend LONG'dan |
| Mekanizma taraması 1 (36 iki yönlü olay kümesi) | FDR'dan geçen yok; tekrar eden tema: zorunlu satış sonrası LONG (fiyat↓ & OI↓ 24h → 72h long, +90 bps, t 2.0) |
| Tarama 2 (likidasyon, büyük işlem, spot-perp, kitap, baz, hafta sonu, çift momentumu) | hiçbir şey (64 test, en iyi q 0.80) |
| Tarama 3 (trend topluluğu, göreli güç, oynaklık rejimi, vade sonu, ay dönümü, gün etkisi, ABD açılışı, OI birikimi) | hiçbir şey (80 test, q 0.86); trend varyantları hep pozitif t ~1–1.5 |
| Klasik indikatör taraması (RSI/MACD/BB/EMA/Stoch/ADX/Donchian/Supertrend/Ichimoku/CCI/Keltner/OBV/VWAP/PSAR/WillR × 1h/4h/1d) | **0 / 108**; 1h maliyetle ölüyor, ortalamaya dönüş brüt bile negatif |
| Kombinasyon durumları | 0 / 16 (en iyi sıkışma-kırılım 72h, q 0.25) |
| Katmanlı playbook'lar K1–K8 | 0 / 8; katman arttıkça işlem azalıyor |
| **K2 düşüş trendinde rahatlama rallisini shortla** (parametre walk-forward) | **geçti** (test 35 işlem, +195 bps, t 2.11, q 0.07; rastgele zamanlama p 0.0025) — ama yılda ~12 işlem, 2025 zayıf |
| Playbook 2 (K9–K14: ayna, funding hizası, çeyrek saat açılış dengesizliği, ABD öncesi, funding öncesi baskı) | 0 / 5 |
| GBM (gradient boosting) B24/B72 | alpha t ~0 |
| CVD × OI ailesi | **C4 trend-karşıtı agresörler geçti** (test 33 işlem +191 bps, t 1.92) — K2 ile %40 örtüşüyor; C3 spot-perp CVD ayrışması sınırda |
| Konfluens atlası (günlük durum, 72h tutma) | 0 / 34; durum tek başına edge değil → edge = durum + tetik + yapısal stop |
| Gün içi 5m atlası (1.45 M karar noktası) | 10–30 dk edge'ler var ama birkaç bps; maker 4 bps'i bile geçmiyor |
| Çıkış politikaları (K2/C4) | MFE iki tepeli; K2 için mekanizma çıkışı (OI 24h z ≤ −1.5) ve 168h tutma eğitimde seçildi, testte geçti; C4'te başarısız |
| Rejim matrisi (trend × oynaklık) | para yalnız YUKARI rejimlerde; rejim seçici düz trend-long'u yenemiyor |
| Stablecoin likidite kapısı (trend-long üstüne) | 4 kontrolün hepsinde başarısız |
| Carry (spot long + perp short, funding ≥ %5/yıl) | geçti (DD %0.7) ama 2025–26'da ~0; spot bacağı gerektiriyor |
| Göreli değer (14g kesitsel momentum, çiftler) | brüt Sharpe 0.96 yalnız 2022–24; çiftler/dönüş negatif |
| Walk-forward ridge (16 özellik) | IC 0.011, t 0.72; brüt kazanç = long beta |
| 5m maker taraması (15 dk düşüş dönüşü LONG) | istatistik güçlü görünüyordu ama doğru (gün kümelenmeli) SE ile geçmiyor; maker net −4..−6 bps |
| Eski fikir kataloğu (~40 fikir) motorda | yalnız long momentum pozitif (t ~1.3–1.4), FDR'dan geçen yok |
| Gecikme profili ön elemesi | zorunlu satış toparlanması tek zamanlama izi, 2022'de tekrarlamadı |
| MTF rejim/genişlik filtresi | taban trend t 2.9; genişlik filtresi dışı-örnekte tekrarlamadı (overfit) |
| Seviyeler, MTF tuzak, likidasyon haritası | anlamlı aday yok; likidasyon haritasında look-ahead bulundu |
| TREND_LIQ ve TREND_BREADTH_LIQ portföyleri (kayıtlı) | son 12 ay +%9, DD −%4 güzel görünüyordu; **zamanlama kontrolleri FAIL** — her gecikmeli kontrol ≥ taban → trend maruziyeti, zamanlama değil |
| Yeni veri turu 1 (DVOL, Coinbase primi, stablecoin, Bybit funding/OI, ETF akışı) | kanıtlanmış edge yok; stablecoin girişi LONG tek dikkat çeken (post-hoc) |

### 5.3 Ajan aileleri ve CROWD'un keşfi (2026-10-13)
Aynı protokolle paralel aile çalışmaları (seçim 2022-03 → 2025-10, test son 11 ay; günlük 00:00 UTC karar, 24h, coin başına 1/3).
Aynı dönemde eşit ağırlıklı al-tut: seçim +%90, son 11 ay ≈ −%34, son 3 ay ≈ +%37.

| aile | sonuç |
|---|---|
| **Türev pozisyonlanması** | **P1 kalabalığa karşı** (Binance global hesap L/S oranının 90 günlük z'si, 24 saat ortalaması > 0.5 → short, < −0.5 → long): seçim +%371 / Sharpe 1.16, test +%46 / 1.17, test ızgarası 6/6 pozitif. P3 "sıkışan kalabalık" benzer. Kaldıraç maliyeti karşıtı ve OI teyitli trend zayıf |
| Kalabalık kaynakları | P1 (global hesap) en iyisi; top-trader hesabı karşıtı ve OI teyitli kalabalık benzer ama P1'le yüksek korelasyonlu; taker L/S karşıtı ve "kalabalık − top-trader" testte çöktü |
| Zamanlama / çıkış / boyut katmanı | ön kayıtlı seçim P1'i yenemedi; yalnız ters-oynaklık boyutu iki dönemde de iyileştirdi (post-hoc) |
| Borsalar arası kalabalık (Bybit vb.) | sinyali güçlendiren varyant yok |
| Başka coinlerde (5 büyük altcoin) | **genellenmiyor** (kendi sinyaliyle) |
| Akış / para akışı (4h) | aday yok |
| Piyasa yapısı / çapraz varlık | aday yok |
| Oynaklık / opsiyon (DVOL, VRP) | trend long + implied vol boyutu seçildi; sepetle korelasyon yüksek (0.51) → eklenmedi |
| Yatay piyasa: aralık kenarı dönüşü | aday yok (60 ayarın 54'ü negatif) |
| Yatay piyasa: çiftler / carry | formel geçen var ama test Sharpe'ı artırmıyor |
| Makro günleri (FOMC/CPI) | olay günlerinde düz kalmak mekanik geçti, desteklenmiyor |
| Fear & Greed | negatif korelasyon yüzünden formel geçti; anlamsız |
| Emir defteri derinlik dengesizliği | formel geçti (Sharpe 0.85), sonradan zayıf |
| Yeni veri tipleri (CoinMetrics akışları, opsiyon skew / put-call) | seçilen 3 bacağın hepsi testte para kaybetti |
| Sepete yeni bacaklar | seçim Sharpe'ı artırdı, test Sharpe'ını artırmadı |
| Sıkışma kırılımı (trend takip, %1 risk) | seçim Sharpe 1.18, **son 11 ay 0.0** |
| Strateji rotasyonu (aylık en iyiyi seç) | negatif (son 11 ay −%22.5) |
| "40 ders" hipotezleri (son 6 aydan çıkarılan) | geçmişte 0 / 10 doğrulandı |
| Kaldıraç katmanı | koşturulmadı (kullanıcı strateji içi iyileştirme istedi) |
| CROWD üstüne: kazananı koştur / piramit | kötüleştirdi (yalnız maruziyet artıyor); inanç boyutu (|z| ile) karışık |

### 5.4 CROWD_MA200 — bulunan tek tutarlı edge
**Kural:** her coin için Binance global hesap L/S oranının saatlik z-skoru (90 gün pencere, min 30 gün), son 24 saat ortalaması. Günlük
00:00 UTC kararı: > +0.5 → short, < −0.5 → long, arası düz. Boyut coin başına 1/3; işlem yönü 200 günlük SMA rejimine **tersse** yarım
(1/6). 24 saat tutulur. Mekanizma: perakende kalabalığın yanlış tarafta yığılması ve sonrasında zorlanması (stres-getirisi edge'i).

**Performans (BTC/ETH/SOL portföyü, P3):**
- Taker: seçim +%364 / Sharpe 1.42 / DD −%25; son 11 ay +%51 / 1.41 / −%18 (aynı dönemde al-tut −%34).
- Limit emirle giriş (maker): Sharpe 1.42 → 1.56, aynı riskte yılda ~+7 puan.
- %25 yıllık oynaklığa ölçeklenmiş: ~%38 yıllık, DD ~−%19.
- Kazancın çoğu SMA ile aynı yönlü kararlardan (+13 bps/karar); ters yönlüler ~+2 bps (yarım boyut bu yüzden).
- Hafif short eğilimli ama simetrik bir kural; tek başına "sadece short" değil.

**Denenip CROWD'u iyileştirmeyenler:**
| deneme | sonuç |
|---|---|
| Varyantlar (eşik, pencere, histerezis, min tutma, ters-oynaklık, inanç, yön filtreleri) | önceden konan %10 Calmar barını geçen yok; XF / ters-oynaklık yalnız son 11 ayda iyi |
| Karar sıklığı (5 dk … günlük) | edge ufukla ölçekleniyor; doğru ölçek günlük (1–6 gün); 5 dk = daha çok maliyet |
| Hacim-saati kararları | tutarsız |
| Bağlam filtreleri (OI, funding, taker, oynaklık, trend, top-trader…) | ön kayıtlı ölçütü geçen bağlam yok (3 farklı birimde) |
| Fiyat stopları (sabit %, ATR, zaman-çürümeli) | ya etkisiz ya getiriyi %50–100 kesiyor |
| Kullanıcının DD merdiveni (−%10'da yarı, −%12, −%15 tam çık) | getiriyi öldürdü (whipsaw) |
| "Akıllı" tez-geçersizleşme çıkışları (6 kural, FLAT/HALF) | hiçbiri kabul edilmedi — tetik günlerinde pozisyon hâlâ kazanıyor |
| Likidasyon sonrası toparlanma, zaman-stopu | boğa kayması / getiri kaybı |
| Dinamik oynaklık hedefleme (DVT60, ön kayıtlı) | reddedildi (ısınma artefaktı); post-hoc Sharpe artıyor ama kazanç neredeyse tamamen son 11 aydan |
| Borsalar arası ortalama kalabalık | iyileştirme yok |

**Risk paketi:** sabit %15 oynaklık hedefi (DD −%9..−12) önerildi; −%15 kill-switch geçmişte hiç tetiklenmedi; 4σ felaket stopu 16 günde
tetiklendi, yılda ~1 puan maliyet → sigorta olarak tutuldu. Kaldıraç: tam Kelly ≈ 4x doğal (tarihsel), edge yarıya inerse ≈ 2x;
5x kaldıraç edge yarıya inerse batırır → ≤ 1.5–2x doğal önerildi.

**Boyutlandırma çalışmaları ve geçmişe uydurma kontrolleri:**
- Hacim sıçraması boyutu (S_VOL, 24h hacim z'sinin yüzdeliği; 0.5/1/1.5): ön kayıtlı testi geçti, ama 2023+ dışı-örnekte katkısız ve
  13 altcoinin yalnız 5'ine transfer oluyor → en zayıf bileşen.
- Kalabalık yaygınlığı (diğer coinlerin kaçı aynı yönde aşırı): son 11 ayda güçlü (Sharpe ~2.1), ama **2022-03 → 2025-10'da Sharpe'ı
  düşürüyor** (1.56 → 1.47). Yalnız BTC/ETH/SOL'den ölçülen sürüm daha da zayıf → canlıdan çıkarıldı.
- 16 tasarımlık menü (maliyet × hacim × yaygınlık × DVT) üzerinde yıllık walk-forward seçim: dışı-örnek Sharpe 1.68 (resmi 1.33);
  tüm-veri kazananı 1.80–1.82; uydurma payı ~0.14 Sharpe; parametre platosu stabil; deflated Sharpe güçlü. Ama sıkı ön kayıtlı kurala göre
  yalnız **limit emir** kalıyor.
- **Sonuç:** sağlam tek iyileştirme maker girişi. Diğerleri paper'da izleniyor.

**Yeni veri (newdata2) ile boyutlandırma (2026-10-16, ön kayıtlı, 15 varyant):** yalnız **BTC zincir üstü işlem ücreti yüksekken
pozisyonu büyütmek** kabul edildi (Sharpe 1.56 → 1.76; seçim 1.79, son 11 ay 1.66). Post-hoc: dairesel kaydırma şans testi p 0.017
(iki dönem birden 0.007), eşik platosu 1.67–1.79, hacimle korelasyon ~0.3, oynaklıkla ~0; ama 2023 ve 2024'te katkı yok/negatif.
Umut verici, kanıtlanmamış. Reddedilenler: CFTC kaldıraçlı fon / varlık yöneticisi pozisyonu, Hyperliquid funding ve Binance'le farkı,
işlem sayısı, tekil adres, COIN-M OI ve taker oranı.

### 5.5 Altcoinler
| deneme | sonuç |
|---|---|
| 13 altcoinde kendi CROWD sinyali | 13'ün 3'ü kabul |
| Altcoinde **BTC'nin** kalabalık sinyalini kullanmak | 13'ün 9'u kabul; 10/13'te kendi sinyalinden iyi |
| Altcoin programı: 6 kural + kombinasyon | P3'ten bağımsız alpha t < 1.65; P3 + kombinasyon 50/50 Sharpe artırıyor ama DD −25 → −31 (2024-08 → 2025-04 ortak düşüş) |
| Coin'e özel kural seçimi ("bu coinde şu çalışır") | kalıcı değil (sıra korelasyonu −0.07); geçmişte en iyiyi seçmek rastgeleden kötü |
| En iyi altcoin sepeti | coin başına 7 kuralın ortalaması (Sharpe 1.27, 2023-09'dan) — DD eşitli testte çekirdeği zayıflatıyor |
| Kesitsel göreli kalabalık | 2024 ortasından sonra tersine döndü |
| Token unlock öncesi düşüş | −193 bps (T−5..T−1), 6/6 coin, ama rastgele günlere karşı p 0.117 → geçmedi |
| Evren seçimi hatası | ilk 13 coin hacme değil listeleme yaşına göre seçilmişti; düzeltildi (§3) |
| "Ciddi 20 altcoin" evreninde CROWD | **henüz koşulmadı** (veri yeni indi) |

### 5.6 Diğer (2026-10-14/15)
| deneme | sonuç |
|---|---|
| Göreli fiyatlama (BTC VRP, baz, carry) | VRP gerçek ama küçülüyor; baz/carry'de edge yok |
| Opsiyon primleri / akışı | yalnız kalabalık koşullarında VRP; opsiyon akışında bilgi yok (örneklenmiş veriyle — tam veriyle tekrar edilebilir) |
| Maker yürütme taraması (kısa ufuklar) | kısa ufuk etkileri maker'la bile negatif; yalnız 72h kalabalık z ve 24h akış (q 0.124) geçiyor |
| Kapı (gate) tasarımı denetimi | yeni kapı tasarımı kampanya yanlış kabulünü ~%40'tan %1–4'e indiriyor; ama tek adayı teyit gücü bilgiyle sınırlı |
| Zaman ölçeği atlası (54 aday) | yanlılıksız tahminciyle 9'u anlamlı, çoğu kalabalık/trend ailesinde |

---

## 6. Kapalı yollar — tekrar önermeyin (bu veri/ölçek/maliyetle "gösterilemedi")
- 1h ve alt-saat yönlü indikatör/zaman dilimi taramaları; klasik indikatör sweep'i; gün içi atlas (maker/ücret katmanı olmadan).
- Durum-tabanlı (state-only) bağlam atlasları; katman üstüne katman eklenen playbook'lar.
- Stablecoin likidite kapısı; trend-long üstüne rejim seçici; aylık strateji rotasyonu.
- CROWD üstüne fiyat stopları, DD merdiveni, zaman-çürümeli stop, tez-geçersizleşme çıkışları, piramitleme, kazananı koşturma.
- Coin'e özel kural seçimi; kesitsel göreli kalabalık; listeleme yaşına göre seçilmiş altcoin evreni.
- Borsalar arası kalabalık ortalaması; COIN-M kalabalık oranı (veri yok); OKX L/S (veri yok).
- 2022 öncesi veri eklemek (kullanıcı reddetti).
- K2/C4 (geçti ama seyrek; kullanıcı ilgisini kaybetti — kendisi açmadıkça önermeyin).
Not: "kapalı" = mevcut veri, ölçek ve maliyetle gösterilemedi; kalıcı hüküm değil.

## 7. Açık / umut veren işler
1. **Forward kanıt:** CROWD'un üç paper bacağı (resmi taker, limit emirli A, A + DVT) gerçek zamanlı kaydediliyor; önceden yazılı kural:
   6 ay sonra A ile B karşılaştırılır. Asıl kanıt buradan gelecek.
2. **"Ciddi 20 altcoin" evreninde CROWD** ve bu coinlerin kalabalıklarının BTC/ETH/SOL için yaygınlık ölçüsü olarak yeniden testi
   (eski yaygınlık testi rastgele seçilmiş 13 coinle yapılmıştı).
3. **Tam Deribit opsiyon verisi:** put/call hacmi, blok işlem payı, skew, IV − RV — örneklenmiş veriyle yapılan "bilgi yok" sonucu tam
   veriyle yeniden ölçülmeli.
4. **Spot aggTrades:** spot büyük işlem akışı ve spot–perp akış farkı (C3 sınırda kalmıştı).
5. **BTC işlem ücreti boyutu:** paper bacağı olarak izlenmeye aday; mekanizma araştırılmalı (2023–24 Ordinals ücret şişmesi etkisi).
6. **Carry:** spot bacağı olan bir motorla tekrar (perp-only motor koşamıyor).

## 8. Canlıya geçiş durumu (soyut)
- CROWD için canlı yürütücü yazıldı ve **kuru (dry) modda** çalışıyor: paper kararlarını okur, limit emir (post-only) → 60 dk sonra piyasa
  emri, borsa tarafında 4σ felaket stopu (Binance koşullu emirleri Aralık 2025'ten beri ayrı "algo" servisinde), kill-switch, uyuşmazlık
  uyarıları. Canlı mod çift kilitli; anahtarları yalnız kullanıcı girer.
- **Küçük sermaye sorunu:** BTC'nin en küçük lotu 0.001 (~82 $), ETH'nin min işlem tutarı 20 $. 100 $ ile pratikte yalnız SOL işlem görüyor;
  üç coin için ~250–300 $ gerekiyor.
- Binance eski testnet kapandı; yerini hesap içinden açılan Demo Trading aldı.

## 9. Sözlük
- **P1:** kalabalığa karşı ham kural (MA200 boyutu yok). **P3:** BTC/ETH/SOL portföyü, coin başına 1/3.
- **CROWD_MA200:** P1 + 200 günlük SMA'ya ters işlemlerde yarım boyut.
- **Maker / limit giriş:** karar kapanışında limit emir, 60 dk içinde dolmazsa piyasa emri.
- **S_VOL / yaygınlık / DVT:** hacim yüzdeliği boyutu; diğer coinlerin kalabalık aşırılığı boyutu; 60 günlük oynaklık hedefleme.
- **Seçim / test / son 3 ay:** 2022-03 → 2025-10 / 2025-11 → 2026-10-14 / son 3 ay.
- **Post-hoc:** sonuç görüldükten sonra yapılan, seçime girmeyen analiz.

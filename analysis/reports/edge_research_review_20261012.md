# Edge araştırması — review özeti (2026-10-12)

BTC/ETH/SOL perp (Binance USD-M), veri 2022-01 → 2026-10. Hepsi **keşif seviyesi**; hiçbiri kayıtlı deney (registered run)
veya canlı/shadow kanıtı değildir. Canlı emir yok, `config/pipeline_freeze.json` değişmedi.

## 0. Review sonrası güncelleme (2026-10-12, aynı gün)

Dış review'un bulduğu dört kod hatası düzeltildi ve K2/C4 yeniden ölçüldü. **Bu bölüm aşağıdaki rakamların yerine geçer.**
- Düzeltmeler (commit 490b9781): `known()` artık 2 saatten eski değeri taşımıyor; likidasyon haritası ve hacim profili ızgaraları sabit
  çapalı (gelecek fiyat geçmişi değiştirmiyor); Coinbase primi USDT/USD ile düzeltildi; K2/C4 için tek nedensel karar üretici + tek
  yürütme modeli (`tools/k2c4_core.py`); nedensellik testleri `tests/test_research_causality.py`.
- Yeniden ölçüm (`analysis/strategy_factory/ideas/k2c4_reeval_20261012/RESULTS.md`):
  - K2 72h test **+114 bps** (önce +195), K2 168h +243, C4 +196 (değişmedi).
  - Ortak cüzdanda K2+C4: test 57–59 işlem, +159 / +234 bps; 7 günlük blok t 2.3–2.4; ortak cüzdan rastgele null payı ≤ 0.002.
  - BTC katkısı her sette zayıf (−10 … +71 bps); kazanç ETH ve SOL'den.
  - **Deflated Sharpe ile hiçbir set anlamlı değil** (en iyisi N=100 deneme varsayımında DSR 0.43). Doğru ifade:
    "keşif kapılarını geçti, kanıt değil".
- Forward defteri v1 başlamadan geri çekildi (kararı geç ve geriye tarihli listeliyordu). v2: ekleme-yalnız karar günlüğü,
  başlangıç 2026-10-14, etiket `k2c4-forward-source-v2-20261014`.
- Sıradaki: önceden kayıtlı bağlam katkı ayrıştırması (trend + tetik, + OI, + CVD, + funding/Coinbase, tek tek çıkarma).
- Likidasyon haritası doğrulaması (§5'teki korelasyon) eşzamanlıdır; gelecek likidasyonu öngördüğünü göstermez.

## 1. Yöntem ve disiplin

- **Önce kural, sonra sonuç:** Her çalışmanın kuralları ve geçme şartları sonuç hesaplanmadan `HYPOTHESES.md` olarak commit'lendi.
  Sonra koşuldu, sonuç `RESULTS.md` olarak eklendi. Sonradan eklenen analizler "post-hoc / tanı" diye etiketlendi.
- **Walk-forward:** Parametre gereken yerlerde seçim yalnız eğitim döneminde (2022-03 → 2024-07), en iyi tek nokta değil
  **plato skoru** (nokta + komşularının medyanı) ile; test dönemi (2024-07 → 2026-10) dokunulmadan.
- **Çoklu test:** Benjamini–Hochberg (q ≤ 0.10) aile içinde.
- **Zamanlama null'u:** Aynı bağlamda rastgele zamanlı girişlerle karşılaştırma (2000 çekiliş). Amaç "kazanç trend/beta'dan mı,
  giriş anından mı" sorusunu ayırmak.
- **Maliyet:** 20 bps gidiş-dönüş (taker 5+5, kayma 5+5), gerçek funding. t = güne göre kümelenmiş SE.
- **Yürütme:** Sinyal kapanmış mumda bilinir, giriş sonraki mum (bilinme-zamanı ızgarası, `tools/combo_context_study.py`).

## 2. Ne denendi, ne çıktı (kronolojik)

| # | çalışma | araç | sonuç |
|---|---|---|---|
| 1 | Tek mekanizma taramaları (funding, OI, premium, taker, likidasyon, BTC öncülüğü, takvim/seans) | `tools/mechanism_screen_2023*.py`, `tools/delay_profile_screen.py` | FDR'dan geçen yok; forced-selling rebound 2022'de tekrarlamadı |
| 2 | 5m maker taraması, ridge walk-forward, göreli değer | `tools/micro_5m_screen.py`, `tools/ridge_walkforward_screen.py`, `tools/relative_value_study.py` | maliyet sonrası yok; ridge IC 0.011; göreli değer yalnız 2022–24 |
| 3 | Eski agent fikirleri bizim fonlanmış motorda | `tools/idea_engine_screen.py` | yalnız long momentum zayıf pozitif (t ≈ 1.3) |
| 4 | Trend primi (TSMOM) | `tools/trend_premium_study.py` | **tutarlı**: long-only Sharpe ~1.1 |
| 5 | Yeni veri (DVOL, Coinbase primi, ETF, Bybit, stablecoin) | `tools/new_data_screen.py` | yalnız stablecoin girişi zayıf pozitif |
| 6 | Rejim × arketip matrisi, walk-forward rejim seçici | `tools/regime_matrix_study.py` | para yalnız yükseliş rejiminde; seçici trend-long'u geçemedi |
| 7 | Portföy kolları: likidite kapısı, carry | `tools/portfolio_sleeves_study.py` | likidite kapısı 4/4 kaldı; carry histerezis geçti ama getirisi 2025–26'da ~0 |
| 8 | 18 klasik indikatör × 1h/4h/1d × long/short (108 test) | `tools/indicator_sweep.py` | 0/108; 1h maliyetle ölüyor; mean reversion brüt de negatif |
| 9 | Birleşik durumlar (8 durum × 2 ufuk) + LightGBM walk-forward | `tools/combo_context_study.py` | 0/16 ve 0/2; S8 (sıkışmadan kırılım) en iyi ama q 0.25 |
| 10 | Katmanlı playbook'lar K1–K8 (bağlam → kurulum → tetik → teyit → stop → çıkış) | `tools/playbook_study.py` | 0/8; katman arttıkça işlem sayısı çöküyor |
| 11 | Aynı playbook'lar parametre walk-forward ile | `tools/playbook_param_wf.py` | **K2 geçti** |
| 12 | Literatürden fikirler K9–K14 (K2 aynası, funding–4h bağlam, çeyrek saat dengesizliği, seans, funding ödemesi) | `tools/playbook2_wf.py` | 0/5 |
| 13 | CVD × OI ailesi C1–C4 | `tools/cvd_oi_wf.py` | **C4 geçti**; C3 kıl payı (null 0.12) |
| 14 | Bilgi ailesi uyum atlası (günlük, 1 737 hücre) | `tools/confluence_atlas.py` | 0/34; durum tek başına yazı-tura (%48 işaret tutarlılığı) |
| 15 | Intraday 5m aile atlası (1.45 M karar noktası) | `tools/intraday_atlas.py` | kalıplar yön olarak kalıcı (15 dk %74) ama < 7 bps, maliyetin altında |
| 16 | Çıkış politikaları (17 kural) ve uzun tutma (≤ 168 saat) | `tools/exit_policy_study.py`, `tools/long_hold_study.py` | K2'de mekanizma çıkışı ve 168 saat tutma geçti; C4'te 72 saat en iyi |
| 17 | Likidasyon haritası M1–M3 (modellenmiş OI × kaldıraç katmanı) | `tools/liq_map_wf.py`, `tools/liq_map_validation.py` | 0/3; harita gerçek COIN-M likidasyonlarıyla günlük Spearman 0.70–0.81 |
| 18 | Piyasa yapısı V1–V4 (AVWAP, hacim profili value area, haftalık tepe/dip) | `tools/levels_wf.py` | 0/4; trend ailesi V1/V3 null'u geçiyor ama q 0.42 |
| 19 | Aynı mekanizma hızlı ölçekte F1–F3 (4h trend, 1–2h tetik) | `tools/mtf_trap_wf.py` | 0/3, negatif — mekanizma hızlandırınca dağılıyor |

Her çalışmanın kuralları ve sonuçları `analysis/strategy_factory/ideas/<çalışma>_20261012/{HYPOTHESES,RESULTS}.md` içinde.

## 3. Keşif kapılarını geçen adaylar (rakamlar review öncesi; güncel hali §0)

İkisi de aynı mekanizma: **trendin tersine kaldıraçla binen kalabalığın sıkışması.**

**K2 — düşüş trendinde rahatlama rallisini short'lamak**
- Bağlam günlük TSMOM ≤ −0.5.
- Kurulum: 72h getiri z ≥ 0.5, OI 72h z ≥ 0.5, funding z ≥ 0.
- Tetik: 12 saat içinde kapanış önceki 4h dibinin altında.
- Teyit: taker alış 4h < 0.5 ve Coinbase primi z ≤ 0.
- Stop: son 24h zirvesi.
- Sonuç:
  - Test (72h tutma): 35 işlem, +195 bps/işlem, t 2.11, q 0.07.
  - Aynı bağlamda rastgele short ≈ 0 bps; zamanlama null p 0.0025.
  - 168 saat tutma: test +275 bps.

**C4 — trende karşı agresif pozisyon açanları sıkıştırmak (iki yönlü)**
- Bağlam |TSMOM| ≥ 0.5.
- Kurulum: 72h trende karşı hareket z ≥ 1.5, perp CVD trende karşı z ≥ 0.5, OI 72h z ≥ 0.
- Tetik: 12 saat içinde önceki 4h ucunu trend yönünde geri alma.
- Sonuç:
  - Test: 33 işlem, +191 bps/işlem, t 1.92, q 0.055, zamanlama null 0.014.
  - Izgaranın 81 noktasının **%100'ü** testte pozitif.
  - K2 ile ~%40 örtüşme; K2'nin zayıf yılı 2025'te güçlü.

**Motor (`run_economic_engine`, %3 sabit mark stop, 2 000 USDT/işlem, 10 000 USDT cüzdan):**
- 2023-09 → 2026-10: K2 +1 388, C4 long +638, C4 short +442 USDT.
- 2022-01 → 2023-09 (mark vekili): K2 +3 342, C4 short −577 USDT.
- Toplam ≈ yılda ~%9–11 (işlem başı risk ~%0.6).

**Trend-long ile birleşim** (`tools/trend_k2c4_portfolio.py`, araştırma simülasyonu):
- Korelasyon günlük 0.02, aylık −0.10.
- %25 boyutla:
  - trend tek: %7.5/yıl, Sharpe 1.08, DD −7.1%
  - birleşim: %26.8/yıl, Sharpe 1.85, DD −12.6%
- Birleşimde her yıl pozitif; test yılları 2025 +21%, 2026 +15%.

## 4. Review'da özellikle bakılması gerekenler (bilinen zayıflıklar)

1. **Örnek küçük:** K2/C4 test dönemi her biri 33–35 işlem; yılda ~12 işlem. 72 vs 168 saat farkı gürültü bandında.
2. **Veri daha önce görüldü:** 2022–2026'nın tamamı önceki çalışmalarda görülmüştü. K2/C4 kurulum fikirleri daha önce görülen
   sonuçlardan (S5/S3, K2) esinlendi. Gerçek kanıt yalnız forward'dan gelir.
3. **2022 örneklem içi:** K2/C4 parametreleri 2022-03 → 2024-07'de seçildi; birleşimdeki 2022 +%52 şişkin olabilir.
4. **Motor yapısal stopu desteklemiyor:**
   - Motor sonuçları sabit %3 stopla, araştırma simülasyonu yapısal stopla.
   - Mutlak getiri seviyeleri bu yüzden farklı (araştırma ~%19/yıl vs motor ~%11/yıl, aynı boyuta yakın).
   - Long ve short ayrı cüzdanlarda koştu.
5. **Aile içi çok deneme:** ~20 çalışma, yüzlerce varyant. FDR her aile içinde uygulandı, aileler arası değil. Toplam deneme
   sayısı düşünülünce K2/C4'ün tek başına anlamlılığı abartılmamalı. Güven kaynağı, iki bağımsız veri yolunun (funding/Coinbase ve
   CVD) aynı mekanizmayı göstermesi ve rastgele zamanlama kontrolleri.
6. **Düzeltilen hatalar (review için şeffaflık):**
   - Combo S8 önce iki duruma bölünmüştü, plana uygun olarak tek duruma birleştirildi.
   - Birleşim analizinde aynı coinde üst üste binen işlemler önce sayılmıştı; coin başına tek pozisyon kuralıyla düzeltildi.
   - F2 plan tablosunda yazım karışıklığı var; kodda kastedilen koşul uygulandı (belgelendi).
   - Önceki oturumda 5m taramasının t'si günlük ortalamaların ortalamasıyla hesaplanmıştı; olay ortalaması / kümelenmiş SE'ye düzeltildi.

## 5. Sunucudan öğrenilenler (salt-okuma, 2026-10-12)

- **3 emekli referans strateji forward'da kaybetti:** 10 Eylül → 12 Ekim, 30 paper işlem, −253 bps/işlem. Emekliye ayırma doğru çıktı.
- **Gerçek yürütme maliyeti:** Gözlenen kotasyon dolumu ile saat açılışı arasındaki fark giriş +0.7 bps, çıkış −0.7 bps; gecikme ~13 sn.
  Motorun 5 bps/taraf kayma varsayımı bu ölçekte muhafazakâr.
- **Aynı ayda K2/C4:** Hiç sinyal yoktu (son sinyaller Haziran–Eylül başı); kötü ortamda dışarıda kaldılar.
- **Likidasyon toplayıcı:** Kullanıcı onayıyla 2026-10-12 20:18Z'de açıldı; gerçek likidasyonlar artık birikiyor.

Ayrıntılar: `analysis/strategy_factory/ideas/server_review_20261012/RESULTS.md`.

## 6. Şu anki durum ve sonraki adımlar

- **Forward kilit defteri:**
  - K2 + C4, başlangıç 2026-10-13T00:00Z, dondurulmuş kod etiketi `k2c4-forward-source-20261013` (c053de8a).
  - Karar: 30 tamamlanmış işlem ya da 2027-10-13 (ortalama > 0, tek yönlü t ≥ 1.645, bağlam null ≤ 0.10).
  - Erken durdurma: 10 işlemden sonra ortalama ≤ −100 bps.
  - Plan: `analysis/strategy_factory/ideas/k2c4_forward_20261013/FORWARD_PLAN.md`.
- **Mühendislik:**
  - Motora yapısal stop + uzun tutma.
  - K2/C4'ü kural programı olarak tanımlamak.
  - Kayıt ve kontroller.
  - Trend + K2 + C4'ü tek cüzdanda motordan geçirmek.
  - Sunucu shadow'u ancak bunlardan ve freeze kararından sonra.
- **Veri:** Eksik futures aggTrades (2022–23 boşlukları) indirilecek. Gerçek likidasyon arşivi birkaç ay içinde M1–M3'ü yeniden test etmeye yeter.

## 7. Bu veri / ölçek / maliyet altında başarı gösterilemeyen yollar (kalıcı hüküm değil)

İndikatör taramaları, rejim seçici, stablecoin likidite kapısı, ML (ridge/GBM), saat/seans/funding saati kalıpları,
range/mean-reversion oyunları, likidasyon süpürmesi sonrası dönüş, mekanizmanın 4h/1h ölçeğe hızlandırılması,
alt-saat yönsel taramalar (maker/ücret modeli olmadan).

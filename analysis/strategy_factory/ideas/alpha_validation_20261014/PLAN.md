# Alpha doğrulama yürütmesi (E1–E4) — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Görev: ALPHA_VALIDATION_EXECUTION. Strateji parametreleri DONDURULMUŞ; yeni strateji arama/optimizasyon yok; emir yok.
Tüm geçmiş pencereler daha önce incelendi: buradaki her sonuç **tarihsel tanı**dır, yeni OOS değildir.
Araç: `tools/alpha_validation.py {e1,e2,e3,e4} OUT_DIR`; çıktılar bu klasöre ayrı JSON olarak; mevcut sonuç dosyalarına dokunulmaz.
Pencereler: SEÇİM 2022-03-01 → 2025-11-01, TEST 2025-11-01 → 2026-10-11, TAM 2022-03-01 → 2026-10-11. Tohum 20261014.

## E1 — CROWD_MA200 bağımsız alpha ayrıştırması
- Getiri: `crowd_basket.daily_book(frames, crowd_basket.crowd_ma200)` (10 bps/taraf + funding). Önce +364% / +51.4% yeniden üretilir.
- Net/brüt maruziyet: saatlik Σ held / Σ |held| (coin başı ±1/3), günlük ortalama.
- Piyasa faktörü M: aynı motorla 3 coin sürekli long (ağırlık +1).
- Beta: koşulsuz OLS (CROWD ~ M); aşağı/yukarı beta (M⁺, M⁻ ayrı); çöküş-günü betası: M'nin pencere içi en kötü %5 günlerinde OLS ve o günlerde ortalama net maruziyet ile getiri.
- Benchmark'lar (aynı motor, aynı maliyet/funding): (a) hep short (ağırlık −1), (b) SMA200 trend (ağırlık = işaret(günlük kapanış − 200g SMA), crowd_ma200 içindeki aynı tanım). Eşit risk: her benchmark, SEÇİM penceresindeki günlük std CROWD'unkine eşit olacak sabit katsayıyla ölçeklenir (katsayı yalnız seçimden).
- Artımlı alpha: CROWD ~ a + b1·M + b2·TREND (ölçeksiz); Newey-West t (5 gecikme); yıllık alpha = 365·a; açıklanan getiri payı = (b1·ort(M) + b2·ort(TREND)) / ort(CROWD); R².
- Rastgele zamanlama null'ları (1000 çekiliş): N1 = günlük karar vektörünün 3 coinde ORTAK dairesel kaydırması (ofset U[60, D−60] gün); N2 = coin başına sabit-değer koşularının (run) sırasının karıştırılması. İkisi de boyutları, tutma sürelerini ve yaklaşık turnover'ı korur. Her pencerede p = P(null Sharpe ≥ gerçek).
- En iyi 1/3/5/10 gün: pencere içinde bu günler 0 yapıldığında toplam getiri; en iyi+en kötü k gün birlikte; en iyi k günün log-getiri payı.
- Blok bootstrap: dairesel, blok 10 gün, 5000 çekiliş; yıllık ortalama, Sharpe, toplam getiri ve artımlı alpha için %90/%95 GA.

## E2 — Nadir olay yeniden kurulumu (S8, K2, C4)
- S8: `tools/combo_context_study.py` part_a mantığı birebir (4 saatlik karar, coin başı çakışmasız, 72s ve 24s); önce 40 olay / +231.6 bps doğrulanır.
- K2/C4: `tools/k2c4_core.decisions/execute`, `tools/k2c4_reeval.load()`; tutmalar K2 168s + C4 72s (ortak) ve K2 72s, C4 72s ayrı; başlangıç 2022-03-01; önce 53/+351 ve 57/+234 bps doğrulanır.
- Defter: giriş/çıkış zamanı, coin, yön, brüt, funding, net (20 bps RT).
- Kümeler: tutma aralıkları [giriş, çıkış] herhangi bir coinde örtüşen olaylar tek kümedir (bağlı bileşenler). Etkin bağımsız sayı = küme sayısı.
- Yoğunlaşma: küme toplam net'ine göre en iyi 1/3/5 küme çıkarıldığında olay başı ortalama net ve toplam.
- Belirsizlik: küme bootstrap (5000) olay başı ortalama net için %90/%95 GA; küme-kümeli t.
- Rejim eşli rastgele giriş (1000): her olay için aynı coin, yön, tutma; giriş saati aynı bağlam havuzundan ve aynı yarıdan (2022-03→2024-07 / 2024-07→2026-10) rastgele: S8 = sıkışma durumu doğru ve saat%4 = 0; K2 = TSMOM ≤ −0.5; C4 = TSMOM·yön ≥ 0.5. Aynı yürütme. p = P(null ortalama ≥ gerçek).

## E3 — Yürütme fizibilitesi
- Ücret ayrımı: 10 bps/taraf = Binance USDⓈ-M VIP0 taker ücreti (dış bilgi, %0.05) + 5 bps varsayımsal kayma; maker %0.02.
- Mevcut tarihsel ölçüm vekilleri: bookdepth ±%0.2 / ±%1 bant nosyoneli (coin ve yıl bazında medyan, kapsama) ve emir büyüklüğüne oranı; 5m OHLC'den Corwin–Schultz spread tahmini (yalnız vekil, ölçüm değil).
- Maliyet duyarlılığı RT ∈ {10, 12, 15, 20, 40} bps: CROWD_MA200, TOP_FOLLOW (yeniden hesap), S8/K2/C4 (defterden brüt − RT), crowd_5m hücreleri (JSON brütünden).
- Sabit ağırlık varsayımı: CROWD_MA200 ve TOP_FOLLOW için "gün içi kayan pozisyon" (birim sabit, ertesi kararda gerçek fark kadar işlem) muhasebesi ile sabit ağırlıklı saatlik MTM karşılaştırması (toplam, Sharpe, turnover).
- İleri ölçüm planı ve maker modelleme gereksinimleri yalnız tasarım (sunucuya kurulum yok).

## E4 — Keşif motoru istatistiksel gücü (sentetik enjeksiyon)
- Veri: gerçek günlük getiriler (00 UTC kapanıştan kapanışa) ve günlük funding, 3 coin, TAM pencere.
- Günlük kitap ailesi: coin başı bağımsız AR(1) sentetik özellik (φ = 0.9, standart). Doğru kural: ağırlık = −işaret(x)·1{|x| > 0.5}, ertesi gün tutulur. Enjeksiyon: ertesi gün getirisine δ·(−işaret(x))·1{|x| > 0.5}. δ, doğru kuralın (maliyet sonrası) TAM dönem beklenen Sharpe'ı 0.5/1.0/1.5/2.0 olacak şekilde 200 çekilişle kalibre edilir.
- Arama zinciri: ızgara k ∈ {0.25, 0.5, 1.0, 1.5} × L ∈ {1, 3, 7} gün yumuşatma × yön {karşı, takip} = 24 hücre; plateau (aynı yönde k ve L komşuları) seçim Sharpe'ıyla; kabul A (mevcut) = seçilen hücrede seçim t ≥ 2 ve test toplamı > 0. Aşama gücü: kâhin hücre test > 0; kâhin test t ≥ 1.96; plateau doğru hücreyi (±1 adım) seçti mi; seçim t ≥ 2; test > 0. Alternatif kapılar (bilgi): B = seçim t ≥ 1.5 ve test > 0; C = seçim t ≥ 2 tek başına.
- Null: δ = 0 → aile başı yanlış kabul; M = 20 ailelik kampanyada en az bir yanlış kabul (doğrudan simülasyon, 500 kampanya); M = 180 için 1 − (1 − p)^M.
- Olay ailesi: coin başı iid N(0,1) olay skoru; doğru kural skor > 2.37, 3 gün tutma; enjeksiyon δ_e ∈ {0, 50, 100, 200, 400} bps olay başı (3 güne eşit dağıtılır); ızgara eşik {2.0, 2.37, 2.75} × tutma {1, 3} gün = 6 hücre; kabul = combo_context A kuralı (BH q ≤ 0.10, t > 0, iki yarıda ≥ 15 olay ve net > 0) ve ayrıca "≥ 100 işlem" kapısı. 500 çekiliş/seviye.
- Teorik güç: ikinci tur tablosu (P(seçim t ≥ 2) × P(test > 0)) ile karşılaştırılır.

## Raporlama
`RESULTS.md` (kısa) + `analysis/reports/alpha_validation_20261014.json`: hangi adaylarda artımlı alpha kanıtı var, hangileri piyasa maruziyetiyle açıklanıyor, hangileri yalnız düşük maliyette ekonomik, hangileri güçsüz, sıradaki en değerli yatırım. Araştırma sonucu ≠ işlem onayı (pipeline_freeze aktif).

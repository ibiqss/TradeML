# Kod ve yöntem denetimi — ara rapor (2026-10-19)

Kullanıcı: "Kurduğumuz sisteme dönüp bakmadık; kod olarak bak, eksikleri düzelt."

## 1. Envanter
`tools/` 316 araç; dönem tarihleri 37 dosyada elle; maliyet sabitleri ~40 dosyada farklı (taraf başı 5 / 10 / 20 bps); 60 ayrı Sharpe / istatistik fonksiyonu.
`run_test_matrix.ps1` takımları eski boru hattını test ediyor; CROWD / K2C4 paper ve araştırma çekirdeğinin (crowd_economics, k2c4_core, k2c4_features,
k2c4_reeval) testi yoktu (yalnız `test_crowd_live.py`).

## 2. Para yolu testleri (`tests/test_money_path_causality.py`, 6 test) ve bulunan hata
- K2C4 girdi dizileri ve kararları: ham girdiler T anında kesildiğinde T'ye kadarki değerler / kararlar değişmiyor (BTC, SOL; 3 kesim noktası). Geçiyor.
- CROWD_MA200 ağırlıkları, TREND_LONG ağırlıkları, z / known yardımcıları: kesime dayanıklı. Geçiyor.
- crowd_economics.coin_book: sentetik seride fiyat + funding + maliyet birebir. k2c4 daily_mtm toplamı = F × Σ işlem neti. Geçiyor.
- **Hata (düzeltildi):** Binance OI verisinde kesinti saatleri 0 olarak kayıtlı (2022-03-07/08, 2023-11-23/26, 2024-07-10…14, 2025-04-11/15, 2025-07-21;
  BTC 42, ETH/SOL 18 satır). log(x/0) → K2C4 OI z'leri BTC'de 76, ETH/SOL'da 36 saat ±sonsuz; +sonsuz "OI z ≥ 0.5" kurulumunu yapay sağlayabilir.
  `combo_context_study`, `cvd_oi_wf` (araştırma) ve `k2c4_features` (paper) sıfır / negatif OI'yi eksik sayacak şekilde düzeltildi. Geçmiş 110 K2C4 işleminin
  hiçbiri değişmedi (kurulumlar gerçek değerlerle de sağlanıyordu); parite birebir. Önleyici düzeltme: kesinti anında paper / canlıda sahte sinyali engeller.
  Sunucudaki paper kodu henüz eski (dağıtım kullanıcı onayı bekliyor).

## 3. Tek araştırma çekirdeği (`tools/research_core.py`, `tests/test_research_core.py`, 9 test)
Dönemler, gerçek ücret profilleri, sharpe / perf / periods, gün kümeli t, Newey-West, Holm, aynı ay rastgele giriş, CROWD-F1 / K2C4 / TREND_LONG bacakları,
eşit risk birleştirme ve portföy katkısı raporu. Raporlanmış rakamları birebir üretiyor (CROWD-F1 1.85 / 1.64, K2C4 1.46 / 1.84). CLAUDE.md'ye eklendi.

## 4. Elek gücü (`tools/gate_power_core.py`, ham `raw/gate_power_core.json`; 500 tekrar, t(4) kuyruk, gerçek takvim)
Gerçek Sharpe'ı bilinen yapay bacak, gerçek CROWD-F1 + K2C4 + TREND_LONG portföyünün yanında. Geçme oranı:

| CROWD korelasyonu | gerçek Sharpe | TEK BAŞINA (seçim ≥ 0.7, yarılar > 0, test > 0) | PORTFÖY (+0.05 seçimde VE testte) | PORTFÖY tek havuz (+0.05 tüm dönem) | İZLEME (yarılar ve test > 0) |
|---|---|---|---|---|---|
| 0 | 0 (yanlış pozitif) | %5.0 | %3.8 | %9.2 | %13.0 |
| 0 | 0.5 | %20 | %15 | %36 | %36 |
| 0 | 0.8 | %45 | %37 | %68 | %62 |
| 0 | 1.0 | %59 | %53 | %81 | %70 |
| 0 | 1.5 | %86 | %78 | %96 | %91 |
| 0.3 | 0 | %3.8 | %0 | %1.0 | %9.6 |
| 0.3 | 1.0 | %55 | %24 | %46 | %65 |

Okuma: kullandığımız "+0.05 hem seçimde hem testte" portföy kuralı, CROWD'dan bağımsız ve gerçekten Sharpe 1.0 olan bir bacağı yarı yarıya (%53), Sharpe 0.8'i
üçte bir (%37) olasılıkla kabul ediyor — dış eleştirinin "Tip-II hata" iddiası doğru. Tek havuzlu portföy kuralı gücü ~1.5–2 kat artırıyor (%81 / %68) ve yanlış
pozitifi %9'a çıkarıyor. Öneri: üç kademeli karar — KABUL (bugünkü kurallar), PAPER-İZLEME (tek havuz portföy kazancı ≥ +0.05 ve yarılar / test negatif değil;
ucuz ileriye dönük kanıt), RED. Kıl payı elenen adaylar bu çekirdekle yeniden değerlendirilmeli.

## F0 — sistem haritası (sunucu, salt okuma)
Çalışan: liquidation-collector (sürekli, OnFailure uyarısı var), crowd-paper (saatlik; 4 betik sırayla: crowd_paper → legs → ext → k2c4_paper; zaman aşımı 600 s),
crowd-live (saatlik, dry), xex-crowd-recorder (saatlik). Eski reference/shadow birimleri kapalı. Son 48 saatte hata kaydı yok, başarısız birim yok. Disk %60 (27 / 45 GB).
Bulgular: (a) crowd-paper, crowd-live, xex-recorder için OnFailure uyarısı yok — çökme yalnız Telegram mesajının gelmemesinden anlaşılır; (b) paper servisinde
bir betik hata verirse arkasındakiler o saat çalışmaz (K2C4 en sonda); (c) shadow-healthcheck zamanlayıcısı kapalı; (d) disk kullanımının kaynağı bilinmiyor.
→ F3 / F7'de ele alınacak.

## F1 — veri bütünlüğü (`tools/data_integrity_audit.py`, ham `raw/data_integrity.json`, test `tests/test_data_integrity.py`)
| seri | bulgu | durum |
|---|---|---|
| perp 1h (BTC/ETH/SOL) | tekrar 0, boşluk 0, OHLC tutarlı | temiz |
| perp 5m | 31 sıfır hacimli bar (borsa durması) | önemsiz |
| spot 1h / Coinbase 1h | 1 / 3 boşluk (en uzun 6–7 s) | `known` 2 s bayatlık kuralıyla korunuyor |
| OI 1h | 18–42 sıfır kayıt (borsa kesintisi) | **düzeltildi** (eksik sayılıyor) |
| metrics 5m OI | 200–460 sıfır; ~10 saatlik donmuş değer dizileri | üretim bacakları kullanmıyor; bazı eski araştırma araçlarını etkiler |
| metrics 5m L/S oranı | ~5 800 eksik kayıt (~20 gün), sıfır yok | CROWD o saatlerde sinyal üretmiyor (güvenli taraf) |
| funding | SOL'da 75 takvim dışı ödeme (aralık değişikliği), 40 ödeme > %0.3 | saat bazlı toplama doğru işliyor |
| %20+ saatlik hareketler | ETH 2020-03-12, SOL 2021-05-19 ve 2022-11-09/10 | gerçek olaylar (COVID, Mayıs 2021, FTX) |

## F2 — araştırma motorları (`tests/test_engine_mechanics.py`, 4 test + F0'daki 6 nedensellik testi)
- Limit emir dolum modeli (`maker_execution.windows`): 5m barlar açılış zamanıyla indeksli; dolum penceresi karar anından sonraki 60 dakika (00:00–00:55 açılışlı barlar),
  "fiyat limiti 1 bp geçerse" kuralı. Geleceği görme yok. Karar fiyatı = 23:00–00:00 saatlik barın kapanışı (00:00'da bilinir).
- K2C4 yürütme: süre çıkışı, stop dolumu (stop ya da boşluk varsa açılış), coin başına tek pozisyon, PENDING sentetik verilerle doğrulandı. Not: giriş karar barının
  kapanış fiyatından (sonraki barın açılışı ≈ aynı fiyat; ihmal edilebilir iyimserlik).
- research_core CROWD (eşik 0.5, OLD maliyet) eski motorla (Lab.p3) birebir aynı.
- **Bulgu (küçük):** funding zaman damgası tam saatten 1–7 ms sonra (00:00:00.002); `funding_hourly` ve paper kodu yukarı yuvarlıyor → 00:00 ödemesi yeni
  pozisyona yazılıyor. Borsa ödemeyi 00:00:00'da açık olan (eski) pozisyondan keser. Etki: CROWD-F1 4.6 yılda −0.8 puan (Sharpe 1.85 → 1.84), K2C4 / trend ~0.
  Düzeltme F3'te araştırma + paper birlikte (parite korunarak).

## F3 — paper çalışma ortamı (`tests/test_paper_runtime.py` 6 test, `tests/test_engine_mechanics.py` +2 test)
**1. Funding hangi pozisyona yazılıyor (F2 bulgusu, düzeltildi).** PnL serileri artık ödemeyi aşağı yuvarlıyor: 00:00:00.002 ödemesi, 00:00'da biten barı tutan,
yani ödeme anında açık olan pozisyona yazılıyor. Özellik serileri (funding z vb.) "bilindiği an" kuralını (yukarı yuvarlama) koruyor; nedensellik değişmedi.
Değişen yerler: `combo_context_study.funding_hourly(accrual=True)`, `crowd_context_all`, `k2c4_features`, `crowd_paper.frame`, `crowd_paper_legs.series`
(ext de bunu kullanıyor). K2C4'te stop bar içinde tetiklenirse o barın kapanışındaki ödeme artık sayılmıyor (`k2c4_core.execute`, iki `daily_mtm`).
Etki (REAL_USDT_BNB): CROWD-F1 seçim Sharpe 1.85 → 1.84, test 1.64; K2C4 1.46 / 1.84 ve TREND_LONG 1.32 / 0.60 iki basamakta aynı.
Paper ↔ araştırma paritesi birebir: 367 karar, 110 işlem, toplam net 3.189554.

**2. Geç / geriye tarihli kararlar (düzeltildi).**
- CROWD paper ve A/B/F, C/D/E bacakları: karar saatinden 60 dakikadan geç yazılan bir karar, kaydı izleyen ilk bar kapanışından açılmış sayılıyor.
  Önceki pozisyon o ana kadar açık kalıyor; bacaklarda limit penceresi kaçtığı için o işlem taker (FALLBACK). Kayıtta `late_entry` alanı var.
  Bir gün, ertesi günün kararı yazılınca (ya da artık yazılamayacağı 02:00'dan sonra) kesinleşiyor.
- K2C4 paper: bir karar sinyal barından sonra fark edilirse (sunucu kapalı, girdi geç geldi) fark edildiği barda giriyor (`exec_time`). Tutma süresini
  aşmışsa atlanıyor. Eski kayıtlarda `exec_time` yok; onlarda sinyal zamanı kullanılıyor.
- **Sunucudaki etkisi.** Sunucu durumunun kopyasında (2026-10-19 16:30, `--no-fetch`) eski ve yeni kod çalıştırıldı. Tek geç karar ilk gün (2026-10-14): kaydedici 19:51'de
  kurulmuş (1191.8 dk gecikme), eski kod 00:00 fiyatından açmış sayıyordu. Sonraki günlerin gecikmesi 1–6.5 dk.

  | 5 gün | eski kod | yeni kod |
  |---|---|---|
  | resmî CROWD_MA200 (taker) | +0.83 % | −0.03 % |
  | bacak A (limit emir) | +0.89 % | +0.02 % |
  | bacak F1 | +0.13 % | +0.13 % (ilk gün düz) |
  | CROWD + K2C4 portföyü | +0.61 % | +0.02 % |

  Paper'ın ilk günlerdeki kârı, kurulum gününün geriye tarihli girişinden geliyordu; gerçekleşebilir ileriye dönük sonuç ≈ 0. 2.–5. günler yalnız funding
  düzeltmesi kadar (≤ 0.003 puan) değişti.
- Not: `k2c4_paper` 2026-10-18'de kuruldu. TREND_LONG ve üçlü portföy satırları 10-14'ten beri geriye dönük hesaplanıyor; 10-14…10-17 günleri ileriye
  dönük kayıt değil, yeniden oynatma. K2C4 ileriye dönük kaydı 10-18'de başladı; henüz karar yok.

**3. Çalıştırma ve uyarılar.**
- `tools/crowd_paper_runner.py`: dört betik sırayla çalışıyor; biri hata verince diğerleri yine çalışıyor (her biri 240 s zaman aşımıyla). Adım sonuçları
  `run_status.json`'a yazılıyor; herhangi bir adım başarısızsa birim başarısız sayılıyor.
- `tradebot-unit-alert@.service` (Telegram, 3 saat bekleme süresi). `OnFailure` crowd-paper, crowd-live ve xex-recorder birimlerine bağlandı. xex birim
  dosyaları sunucudan depoya alındı. Kurulum: `deploy/install_crowd_paper.ps1` (runner, birim, uyarı) ve `deploy/install_unit_alerts.ps1` (live, xex).

**4. Bilerek değiştirilmeyenler.**
- Paper maliyetleri: resmî v1 taker 10 bps/taraf, bacaklar limit 2 / taker 6 bps, K2C4 20 bps gidiş-dönüş. Gerçek ücretlerin (1.8 / 4.5 bps) üzerinde,
  yani temkinli tarafta. Önceden kayda geçirilmiş tanımlar olduğu için aynen bırakıldı; araştırma `research_core` ile gerçek profili kullanıyor.
- Dağıtım: kod yerelde hazır ve test edildi; sunucuya kullanıcı onayıyla tek seferde gidecek (OI ve funding düzeltmesi, geç karar kuralı, runner, uyarılar).

## F5 (öne alındı) — kapı denetimi (`PLAN_gates.md`, `tools/gate_audit.py`, `tools/gate_reeval.py`, ham `raw/gate_audit.json`, `raw/reeval/`)
### A. Kapılarımız gerçek edge'i ne sıklıkla geçiriyor? (1000 tekrar, gerçek takvim, t(4) kuyruk)
| aile | kural | yanlış pozitif (gerçek 0) | gerçek Sharpe 0.8 | gerçek Sharpe 1.0 | gerçek Sharpe 1.5 | asıl öldüren |
|---|---|---|---|---|---|---|
| G1 tek başına, 2 test | seçim ≥ 0.7, yarılar, test, p ≤ 0.05, Holm, korelasyon, %30 ekleme | %3.0 | %33 | %50 | %81 | seçimde p ≤ 0.05 (3.7 yıl yetmiyor) |
| G1 tek başına, 16 test | aynı | %0.1 | %16 | %25 | %62 | Holm (tek başına %26'yı öldürüyor) |
| G2 işlem kuralı, 24 test | ≥ 30 işlem, t ≥ 2, yarılar, test, rastgele p, Holm | %0.4 | %14 | %22 | %57 | Holm (%19) |
| G4 portföy ekleme | +0.05 seçimde ve testte | %3.2 | %35 | %50 | %80 | test dönemi kısa |

| aile | kural | yanlış pozitif (gerçek kazanç 0) | gerçek +0.1 | gerçek +0.2 | gerçek +0.3 |
|---|---|---|---|---|---|
| G3 CROWD üstü katman (oynaklık oranı 0.3 / 0.6) | +0.05 seçim ve test, yarılar düşmüyor | %11 / %11 | %26 / %20 | %51 / %30 | %68 / %44 |
| G5 likidasyon katmanı, 16 ay | +0.05 KURMA ve TEST | %22 / %26 | %32 / %31 | %49 / %37 | %58 / %43 |

Okuma:
- **Tek başına sinyal / işlem kuralı kapıları aşırı sıkı.** 16–24 testlik bir ailede gerçek Sharpe'ı 1.0 olan bağımsız bir edge yalnız %22–25 olasılıkla
  geçiyor; yanlış pozitif ise %0.1–0.4, yani hedeflenenin çok altında. Sebepler: (i) Holm aile hata oranını kontrol ediyor ve 16–24 testte p ≤ 0.004–0.006
  istiyor; (ii) anlamlılık yalnız 3.7 yıllık seçim döneminden ölçülüyor, test dönemi ayrı bir "> 0" koşulu olarak kullanılıyor. "Edge öldürüyor muyuz?":
  bu iki ailede evet.
- **CROWD üstü katman kapıları ters yönde gevşek.** "+0.05 seçim ve test", hiçbir şey katmayan bir değişikliği %11 olasılıkla geçiriyor. Planlar 10–15
  varyant denediği ve çoklu test düzeltmesi yapmadığı için, plan başına beklenen 1–1.5 yanlış kabul var. 16 aylık likidasyon kuralında oran %22–26.
  Gerçek +0.2 Sharpe kazancını ise yalnız %30–50 yakalıyor: bu kapı yazı-tura gibi çalışıyor.
- **Önceden kayda geçirilen PAPER-İZLEME kuralı** (tüm dönem p ≤ 0.10 + BH q = 0.20 + dönemler ≥ 0):
  - G1 / G2'de yanlış pozitif %1–6.5 (≤ %10 şartını sağlıyor), güç Sharpe 1.0'da %44–64 (bugünkü kuralın yaklaşık iki katı).
  - G3'te yanlış pozitif %13, G5'te %26–28 → plana göre katmanlarda kullanılmıyor. Katmanlar için eşleştirilmiş test gerekiyor (aşağıda D).
  - G4'te gücü bugünkü kuraldan düşük (%40 / %50); portföy kuralı aynen kalıyor.

### B. Test döneminin yıpranması
Son 11 ay (2025-11 → 2026-10-14) en az 54 planda kullanıldı; planlarda açıkça sayılan ≥ 250 test var (katman varyantları hariç). Gerçek kalitesi sıfır olan
K adayın en iyisinin 11 aylık beklenen test Sharpe'ı: K = 50 için ≈ 2.3, K = 300 için ≈ 2.9. Son 11 ay artık doğrulama seti değil, havuza katılan
veri. Temiz tek ileriye dönük kanıt sunucudaki paper (2026-10-14'ten beri).

### C. Ölçekli karar (bundan sonra)
- Tek başına sinyal / işlem kuralı: KABUL = bugünkü kural; PAPER-İZLEME = tüm dönem tek yönlü p ≤ 0.10, aile içi BH q = 0.20, yarılar ve test ≥ 0.
- Katman / boyut / çıkış: +0.05 kuralı tek başına kabul sayılmaz. Tüm dönemde eşleştirilmiş blok bootstrap ile kazanç ve P(kazanç ≤ 0) raporlanır;
  P ≤ 0.10 ve dönemlerin hiçbiri negatif değilse PAPER-İZLEME. Bu eşiğin yanlış pozitifi henüz simülasyonla ölçülmedi (açık iş).
- Portföy ekleme: bugünkü kural. Her aday için `research_core.contribution` raporlanır.

### D. Kabul edilen ve kıl payı elenen adaylar, eşleştirilmiş test (REAL_USDT_BNB; tüm dönem 2022-03 → 2026-10-14; likidasyon için 16 ay)
| aday | eski karar | tüm dönem kazanç | %90 aralık | P(kazanç ≤ 0) | dönemler | yeni okuma |
|---|---|---|---|---|---|---|
| F1 (eşik 0.75) vs BASE | KABUL | +0.24 | −0.03 … +0.53 | 0.07 | 2022–23 +0.43, 2024–25 +0.07, test +0.09 | PAPER-İZLEME düzeyinde; kazancın çoğu 2022–23'ten |
| S2 (sıkışma) vs TREND_LONG, 16 ay | KABUL | +0.11 | −0.08 … +0.26 | 0.20 | KURMA +0.12, TEST +0.08 | kanıt zayıf; kabul sayılmamalı |
| R2 (günlük σ-stop) vs F1 | RED | 0.00 | −0.09 … +0.10 | 0.46 | −0.11 / +0.13 / +0.05 | Sharpe nötr; DD'yi azaltan risk aracı olarak tutulabilir |
| R1, R3 | RED | −0.16 / −0.08 | | 0.95 / 0.71 | | red doğru |
| C1 üçlüye ekleme, 16 ay | RED (TREND_LONG'a katkı vardı) | +0.07 | −0.40 … +0.49 | 0.40 | KURMA +0.20, TEST −0.10 | portföye katkı kanıtı yok; tek başına Sharpe 1.22 (p 0.08) |
| C1a üçlüye ekleme | RED | +0.02 | | 0.48 | | aynı |
| IN_LONG (TREND / MACRO bağlamı, 72 s) tek başına | RED (işlem kuralı, Holm 24) | Sharpe 1.27 / 1.44 | | p 0.003 / 0.001 | yarılar 0.44 / 1.95 ve 0.68 / 2.03; test 1.44 / 1.44 | **kapı tarafından öldürülmüş gerçek iz**; 6 varyantın hepsi PAPER-İZLEME |
| IN_LONG_MACRO_72h + TREND_LONG karışımı vs üçlü | RED (sonradan bakılmış) | +0.20 | +0.02 … +0.39 | 0.03 | 2022–23 0.00, 2024–25 +0.46, test +0.26 | en güçlü aday; ancak MACRO bağlamı 6 varyant arasından sonradan seçildi |
| IN_LONG_BASE_72h + TREND_LONG karışımı vs üçlü | RED | +0.07 | −0.10 … +0.27 | 0.25 | −0.15 / +0.38 / +0.12 | zayıf |

Not: IN_LONG long-only. Sharpe'ının bir kısmı piyasa yönü; aynı ay rastgele giriş testi money_flow çalışmasında yapılmıştı. Bu tablo yalnız
portföy-göreli kazancı gösteriyor.

Sonuç:
- Kapılar iki yönde yanlış kalibre edilmişti. Bağımsız sinyalleri fazla sert eledik; IN_LONG bunun açık örneği. CROWD üstü ince ayarları ise fazla kolay
  kabul ettik; S2 zayıf, F1 orta güçte.
- Öneri:
  - IN_LONG_MACRO_72h + TREND_LONG karışımı ve IN_LONG_TREND_72h sunucuda paper-izlemeye alınsın; karar ileriye dönük veriyle verilsin.
  - S2 kabul listesinden "kanıt zayıf"a insin.
  - F1 paper'da kalsın.
  - Bundan sonraki çalışmalar C'deki kurala göre değerlendirilsin; RESEARCH_PROTOCOL buna göre güncellenecek.

### D2 düzeltmesi (2026-10-23): IN_LONG adayı değil — önceki okuma yanlıştı
Önceki tablo IN_LONG'u "kapı tarafından öldürülmüş gerçek iz" diye okudu. O ölçüm, money_flow'un asıl reddetme sebebi olan rastgele giriş
kontrolünü içermiyordu. money_flow'un reddetme sebebi: aynı ay rastgele long'lar işlem başına aynı getiriyi veriyor (MACRO 72 s null p 0.247).
Önceden kayda geçirilen kontrol (`tools/in_long_null.py`, ham `raw/reeval/in_long_null.json`, 300 tekrar): her IN_LONG işlemi aynı coin ve ayda
rastgele bir karar anına taşındı; ardından TREND_LONG karışımının üçlüye göre tüm dönem kazancı yeniden hesaplandı.

| varyant | gerçek kazanç | rastgele medyan | rastgele %95 | p |
|---|---|---|---|---|
| MACRO 72 s | +0.20 | +0.11 | +0.29 | 0.20 |
| TREND 72 s | +0.11 | +0.20 | +0.36 | 0.74 |
| BASE 72 s | +0.08 | +0.13 | +0.30 | 0.71 |
| 24 s varyantları | −0.02 … +0.03 | 0.00 … +0.06 | | 0.44 – 0.72 |

Zamanlamasız rejim bacağı (stablecoin büyümesi > 0 iken sürekli long): Sharpe 0.32, karışım kazancı +0.03.
Sonuç: IN_LONG'un zamanlaması değer katmıyor; kazanç o aylarda long olmaktan geliyor → paper adayı değil, money_flow reddi geçerli.
Ders: long-only bir sinyalin kapıyı geçip geçemediğine rastgele long kontrolü olmadan bakılamaz. Bu kontrol ölçekli kurala eklenmeli: tek yönlü
sinyallerde PAPER-İZLEME için aynı ay rastgele giriş p ≤ 0.10 da şart.
Ayrıca: money_flow özelliklerinde 5 dk metrics OI sıfırları düzeltildi (207 karardan 1'i değişti, sonuç aynı). Özellikler için sıkı nedensellik testi
eklendi: her kaynak kendi bilinme anında kesiliyor ve testin bir saatlik erken kullanımı yakaladığı kasıtlı hatayla doğrulandı.

## F4 — canlı yürütücü (`tools/crowd_live.py`; `tests/test_crowd_live.py` 12 + `tests/test_crowd_live_dry.py` 6 test)
Bulgular (kod okuması):
1. **Kuru mod performans ölçmüyordu.** `DryBinance.equity()` başlangıç sermayesini sabit döndürüyordu: pozisyonlar değerlenmiyordu ve ücret / funding
   yoktu, her emir anında doluyordu. Sonuç: kill-switch kuru modda tetiklenemezdi; 10-16'dan beri biriken kuru kayıt yalnız emir akışını gösteriyor,
   kâr / zarar bilgisi taşımıyor.
2. **Değerlendirilen ile yürütülen strateji farklı.** Yalnız A / B bacakları vardı; F1 ve K2C4 canlıda yok.
3. **Paper ↔ canlı karşılaştırması yoktu.**
4. **Stop açıkları (testnet'te doğrulanmalı).**
   - Pozisyon yerleşene kadar (en çok 60 dk) yeni felaket stopu yok.
   - Yön değişiminde önceki günün `closePosition` stopu yerleşmeye kadar duruyor; ters pozisyonda ne yaptığı borsada görülmeli.
   - Kill-switch `totalMarginBalance`'a bakıyor (gerçekleşmemiş kâr / zarar dahil); saatlik okunuyor, saat içi tepe kaçabilir.

Yapılanlar:
- **Kuru mod gerçekçi hale getirildi.**
  - Limit emir ancak 1 dk mumlar fiyatı 1 bp geçerse limit fiyattan dolar (araştırma / paper kuralı).
  - Piyasa emri karşı fiyattan dolar.
  - Gerçek ücretler (1.8 / 4.5 bps) ve funding düşülür; stop 1 dk mumda tetiklenip stop fiyatından kapanır.
  - Sermaye = cüzdan + gerçekleşmemiş kâr / zarar.
  - Eski hesap dosyası bakiyesini korur (bilinmeyen giriş fiyatı ilk işleme kadar o anki fiyattan değerlenir).
- **F bacağı eklendi** (`CROWD_LIVE_LEG=F`: A ağırlığı, yalnız |z24| ≥ 0.75).
- **Paper ↔ canlı karşılaştırma raporu eklendi.** Her çalışma `equity.jsonl`'a yazılıyor. `tools/live_vs_paper.py` günlük paper bacak getirisi,
  canlı sermaye değişimi, coin bazında paper ağırlığı / canlı hedef / fark sebebi (lot, minimum tutar) ve dolum türü ile ücreti yan yana koyuyor.
- Kurulum betiğine rapor aracı ve uyarı şablonu eklendi.

Testnet kontrol listesi (anahtarları kullanıcı girer; `CROWD_LIVE_MODE=testnet`):
- (a) Limit dolum oranı kuru moddaki 1 bp kuralıyla uyumlu mu?
- (b) Yön değişiminde eski `closePosition` stopu ne yapıyor?
- (c) Stop yerleşmesi, iptal ve yeniden yerleşme.
- (d) Kill dosyası ile pozisyonların kapatılması.
- (e) Ücret ve funding'in borsa gelir geçmişiyle tutması.

K2C4 için tasarım notu (uygulanmadı):
- K2C4 günlük ağırlık değil, olay bazlı. Kararlar ayrı günlükte (`k2c4/decisions.jsonl`); her işlemin giriş barı, yapısal stopu (24 s uç)
  ve süre çıkışı var.
- Canlıda ayrı bir yürütücü gerekir:
  - işlem başına sabit risk (F = 0.25);
  - girişte borsa stopu (yapısal stop, STOP_MARKET);
  - süre dolunca reduceOnly piyasa emriyle çıkış;
  - CROWD ile aynı coin'de net pozisyon çakışması için ortak hedef hesabı (iki yürütücü aynı coin'de tek yönlü modda çakışır).
- Önce kuru modda paper'la parite.

## Red defteri (PLAN_ledger.md; `tools/ledger_reeval.py`, `tools/ledger_contrib.py`; ham `raw/reeval/ledger_*.json`)
10-09 … 10-19 arası ~30 sonuç dosyası tarandı. Maliyet bayrağı karar değiştirmiyor: zamanlama kuralları aynı ay rastgele giriş testiyle elendi ve bu test
maliyetten bağımsız. Ölçekli kuralla yeniden ölçülenler:

| aday | eski karar | yeni ölçüm | yeni okuma |
|---|---|---|---|
| B (DVT 60) vs A, paper | ön kayıtta red | +0.16, P(≤0) 0.06, dönemler +0.05 / +0.03 / +0.77 | PAPER-İZLEME (paper'da kalır) |
| D (BTC ücret boyutu) vs A, paper | 15'ten 1 kabul | +0.20, P 0.09, dönemler +0.08 / +0.42 / +0.11 | PAPER-İZLEME; 15 varyantın en iyisi (seçim etkisi) |
| C (artık alt yaygınlığı) vs A, paper | sonradan tasarlandı | +0.16, P 0.14, ilk yarı −0.13 | kanıt zayıf |
| F1 vs BASE, paper | kabul | +0.24, P 0.07 | PAPER-İZLEME |
| S2, C1 → TREND (16 ay) | kabul | P 0.20 / 0.16 | kanıt zayıf |
| TREND_LONG → CROWD-F1 + K2C4 (paper üçlü satırı) | kabul (CROWD'a göre) | +0.04, P 0.48, test −0.24 | **katkı kanıtı yok** |
| OUT_FLUSH 24 s (para akışı, iki yönlü) | red (Holm 24) | tüm dönem rastgele p < 0.003; +53 vs −29 bps; yarılar +100 / +6, test +58 | tek başına PAPER-İZLEME, ama CROWD-F1 + K2C4'e eklenince −0.10 (P 0.65) |
| C3D 24 s 1 g (spot–perp akışı) | kabul, paper'a hiç konmadı | tek başına 0.71 / 1.66; ekleme +0.07 (P 0.41; ilk yarı −0.22) | tek başına geçerli, portföy katkısı kanıtsız; 37 olay |
| C3D 72 s 3 g, WH 3 g, K2 balina–perakende | red | tek başına kuralı geçiyor; ekleme 0.00 / −0.28 / −0.19 … −0.23 | portföye katkı yok (K2 CROWD'un aynası) |
| C1 / C1a (16 ay) | red | birleşik p 0.07 / 0.067, BH geçer; üçlüye ekleme P 0.40 / 0.48 | tek başına PAPER-İZLEME düzeyi, portföy katkısı yok |
| IN_LONG | red → (yanlış) "öldürülmüş" | rastgele long kontrolü p 0.20–0.74 | red (D2) |
| Opsiyon, makro, newdata3, haftalık kesit, likidite, piyasa hikâyeleri, gamma, likidasyon kaskadı | red | ölçekli kuralı geçen yok | red doğru |

Sonuç: düzeltilmiş sistemle hiçbir elenmiş aday mevcut portföye (CROWD-F1 + K2C4) eşleştirilmiş testte katkı yapmıyor. Tek başına geçerli izler var
(OUT_FLUSH, C3D, C1), ama CROWD ile örtüşüyor ya da çok seyrek. Paper bacaklarında B ve D PAPER-İZLEME düzeyinde, C zayıf. TREND_LONG'un portföye katkısı
kanıtlanmadı. Eski kapıların yanlış kalibrasyonu gerçek bir portföy edge'i öldürmemiş; asıl etkisi zayıf katmanların kabul edilmesi olmuş.

## F6 — depo düzeni
`TOOLS_CATALOG.md` (`tools/catalog_tools.py`, import zincirinden otomatik): 327 aracın 10'u üretimde (sunucuda, araştırma araçlarına bağımlılığı yok),
21'i araştırma çekirdeği, 13'ü denetim, 7'si yalnız testlerde, 74'ü bir çalışmanın kanıtını üretiyor, 203'ü hiçbir yerde kullanılmıyor (eski keşif).
Hiçbir dosya silinmedi; "OTHER" sınıfının arşive taşınması kullanıcı kararı. Test matrisine `production` takımı eklendi (55 test).
CLAUDE.md ve RESEARCH_PROTOCOL güncel yola göre yazıldı; eski ResearchRun / shadow_bundle zinciri arşiv.

## F7 — operasyon
- Günlük sunucu yedeği (02:30 UTC, 14 adet, sha256 manifest, PC'ye çekme betiği).
- Çökme uyarıları: paper, canlı, xex, yedek ve sağlık kontrolü birimlerinde `OnFailure` → Telegram.
- Saatlik bayatlık kontrolü (`tools/ops_health.py`, :40 UTC). Paper ve canlının son çalışması, paper adımlarının hatası, xex yazımı, likidasyon toplayıcısının
  nabzı, son yedek ve disk kontrol ediliyor; ilk koşu 7 / 7 temiz, disk %57.
- Eski `tradebot-shadow-healthcheck` emekli runtime'ı izliyordu; kapalı kalıyor.
- Diskin kaynağı: `/opt/tradebot/venvs` 19 GB (eski sürüm ortamları); kullanıcı kararıyla duruyor.
- Dağıtım kaydı: her kurulum sunucudaki dosyaların sha256'sını yerel kaynakla karşılaştırıp `deploy/deployments.jsonl`'a yazıyor; uyuşmazlıkta kurulum hata veriyor.

## Kapanış (2026-10-23)
Faz F0–F7 ve red defteri tamamlandı. Açık kalanlar (kullanıcı kararı / anahtar gerektirenler):
- testnet kontrol listesi (F4): kullanıcı testnet anahtarlarını girer;
- K2C4'ün canlı yürütücüsü (tasarım notu F4'te);
- 203 kullanılmayan aracın arşive taşınması;
- 19 GB eski sanal ortamlar;
- OUT_FLUSH / C3D paper kaydı (şimdilik eklenmedi).

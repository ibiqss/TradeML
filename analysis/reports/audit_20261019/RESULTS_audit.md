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

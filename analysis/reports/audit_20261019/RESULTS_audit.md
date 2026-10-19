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

# NL_D10_H28 için stop tasarımları — ön kayıt (2026-11-23, sonuçlardan önce)

Bağlam: `gaps_20261123` B1. Günlük stop modeli kaymayı görmüyor; saatlik yükseğe dolumda NL kontrol kapısını kaybediyor (P 0.381), dakikalık
"seviye"de geçiyor (0.089), "dakikanın yükseği"nde geçmiyor (0.137). Bu çalışma stopun **nasıl tetiklenip nasıl uygulandığını** değiştiren
dört tasarımı ölçer. Kural ve olaylar aynı (`NL_D10_H28`, sabit miktar, 461 olay, giriş / tutma / maliyet / funding / delist aynı).
**Durum: DATA_SEEN.** NL'in günlük ve stop günü dakikalık sonuçları görüldü; bu bir aile araştırmasıdır, en iyi sonuç en fazla PAPER-İZLEME alır.

## Ortak uygulama modeli (tüm tasarımlar ve referans için aynı)
Bir stop-market emrinin dolumu, tetik dakikasında: `fill = a + 0.5 × (dakika yükseği − a)`, `a = max(seviye, dakika açılışı)`.
Yani tetik seviyesi ile o dakikanın tepesinin ortası (boşlukta açılıştan). Sınır olarak "dakikanın yükseği" de raporlanır (karara girmez).
Coin bacağı taraf maliyeti 15 bps (kayıtlı kural), BTC 5 bps; BTC bacağı tetik dakikasının kapanışından kapanır.

## Tasarımlar (aile `nl_stop_v1`, BH q birlikte)
- **REF_LAST_150** (referans, mevcut kural): son fiyat 1m yükseği ≥ giriş × 1.5 → tamamı çıkar.
- **S1_NO_STOP:** stop yok; 28 gün ya da delist. Risk yalnız boyutla sınırlı.
- **S2_MARK_150:** tetik **mark fiyatı** 1m yükseği ≥ giriş × 1.5; dolum son fiyat 1m mumundan ortak modelle (seviye = giriş × 1.5).
- **S3_CLOSE_TWAP:** tetik bir **saatlik kapanışın** (son fiyat) giriş × 1.5 üstünde olması; çıkış sonraki saatin ilk 15 dakikasının 1m
  kapanışlarının ortalamasından (TWAP), ek kayma yok.
- **S4_STAGED:** yarısı son fiyat giriş × 1.5'te, kalan yarısı giriş × 2.0'de (ikisi de ortak dolum modeliyle; BTC bacağı aynı oranda kapanır).

## Veri
- Var: günlük (`listings_20261122`), saatlik son fiyat tüm tutma ayları (`hourly_gaps_20261123`), 128 stop günü 1m son fiyat (`minute_stops_20261123`).
- İndirilecek (Vision, S3 aynası): tüm tutma aylarının **mark fiyatı 1h**; herhangi bir tasarımın tetik adayı günleri için 1m son fiyat + 1m mark
  (aday gün = saatlik son fiyat ya da mark yükseği ≥ giriş × 1.5 olan gün; S4 için ≥ 2.0; S3 için ertesi saatin günü). Eksik gün → o olay günlük
  modelle kalır ve sayılır.

## Değerlendirme
Her tasarım için günlük net (`nl_book_with_costs`, sabit miktar) → `research_eval.Ctx.evaluate_series`; olay − kontrol farkı ve takvim ayı blok
bootstrap P. Kontrol grubu **değişmez** (olgun altcoinler, günlük model, mevcut stop): tasarım olaylara gün içi gerçekçi dolum getirirken kontrol
günlük kalır (olaylar için temkinli). Yalnız S1'de kontrol de stopsuz koşar (günlük veriyle mümkün).

## Karar
Bir tasarım **PAPER-İZLEME (NL'in paper kuralı)** alır, eğer: evaluate p ≤ 0.10, aile içi BH q ≤ 0.20, half1 / half2 / test toplamları ≥ 0,
kontrol P ≤ 0.10, ve REF_LAST_150'ye göre eşleştirilmiş blok bootstrap Sharpe kazancı P(kazanç ≤ 0) ≤ 0.10 **veya** tek başına en kötü olay
zararı REF'ten küçük ve Sharpe REF'in en az %90'ı. Birden fazla geçerse en yüksek Sharpe seçilir. Hiçbiri geçmezse NL sıfır ağırlıkla
(yalnız kayıt) izlenir. Betimleyici: tetik sayısı, olay başı ek kayma, en kötü 10 olay, "dakikanın yükseği" sınırındaki sonuç, hesap düzeyi
etkisi (G + 0.5 × XSM + 0.3 × NL).

## Paper'a taşıma
Seçilen tasarım paper kaydedicide gerçek zamanlı uygulanır: tetik anında 1m son / mark fiyatı, emir defterinin ilk 10 seviyesi ve
simüle dolum kaydedilir; geçmişteki ortak dolum modeli bu kayıtlarla doğrulanır.

## Araç ve çıktı
`tools/nl_stops_study.py` (+ `tests/test_nl_stops_study.py`), veri `data/snapshots/nl_stops_20261123/` (sha256 manifest).
Çıktı `RESULTS_nl_stops.md`, `raw/nl_stops.json`, `raw/nl_stops_daily.csv`; defter satırları REF_LAST_150, S1…S4 (`posthoc: true`, `DATA_SEEN`).

# Borsa duyuru olayları — Upbit KRW listeleme, Upbit uyarı, Binance delist — ön kayıt (2026-11-25, fiyat verisi indirilmeden ve sonuçlardan önce)

Kaynak: [veri envanteri](../data_sources_20261125/INVENTORY.md). Bilgi kaynağı (borsa duyuruları) F1'den bağımsız; bu aile hiç test edilmedi
(NL hariç). Duyuru arşivi: `data/snapshots/announcements_20261125` (Binance CMS delist / listeleme / haber, Upbit "거래" bildirimleri;
sha256 manifest; `tools/announcements_data.py`). Zaman: Upbit `first_listed_at`, Binance `releaseDate` (UTC'ye çevrilir).

## Olaylar (başlıktan, önceden sabit)
- **KRW_LIST:** Upbit başlığında "KRW" ve ("디지털 자산 추가" ya da "신규 거래지원"); parantez içindeki tickerlar (KRW/BTC/USDT hariç). Aynı ticker için
  30 gün içindeki tekrar (erteleme / düzeltme bildirimi) atılır.
- **UPBIT_CAUTION:** "유의 종목 지정" ve "해제" yok (uyarı kaldırma değil, konma).
- **BINANCE_DELIST:** "Binance Will Delist ..." başlıkları (Futures / Margin / Alpha / pair kaldırma hariç), tickerlar başlıktan.
Olay yalnız ticker'ın Binance USDT perp'i T anında işlemdeyse sayılır (`binance_um_1d_20261122`; `X`, `1000X`, `1000000X` sırasıyla eşlenir).
Dönem: 2022-03-01 → 2026-10-14 (diğer çalışmalarla aynı), ayrıca 2024–2026 alt dönemi.

## Kurallar (yön ve pencere mekanizmadan, tek değer)
| kural | mekanizma | pozisyon | giriş | çıkış |
|---|---|---|---|---|
| KRW_LIST_FADE | Kore perakende listeleme pompası sonrası dönüş | coin short + BTC long (beta 1) | T + 1 saat sonrası ilk saat açılışı | girişten 72 saat sonra |
| CAUTION_SHORT | uyarı → olası Upbit delist, satış baskısı | aynı | aynı | 7 gün |
| DELIST_SHORT | Binance spot delist → likidite kaybı, satış | aynı | aynı | min(7 gün, perp'in son saatinden 1 saat önce) |

T + 1 saat gecikmesi bilerek konuldu: duyuru anındaki ilk hareket botların. Biz yalnız sonrasını trade edebiliriz.

## Maliyet ve veri
- Coin bacağı, taraf başı ölçülen maliyet (`gaps_20261123`, taker dahil), önceki 30 günün medyan günlük quote hacmine göre: < 10M 11.3,
  10–30M 8.5, 30–100M 8.0, > 100M 6.7 bps. BTC bacağı 5 bps. Gerçek funding (iki bacak), perp verisi pencere içinde biterse %1 ceza.
- Fiyat: Binance Vision aylık 1h USD-M klines, her olayın [T − 50 gün, T + 55 gün] aylarının tamamı (kontrol için) + BTCUSDT → `data/snapshots/announce_events_20261125`.

## Kapılar (her kural ayrı; PAPER-İZLEME için hepsi)
1. olay ≥ 30; 2. ortalama net > 0 ve haftalık kümeli t ile p ≤ 0.10; 3. üç kural üzerinde BH q ≤ 0.20;
4. aynı coin, girişten 7–45 gün önce ya da sonra rastgele giriş saatleri (200 çekiliş, aynı yön, süre ve maliyet) → olay ortalaması
   rastgeleden büyük, p ≤ 0.10 (değişiklik, sonuçlardan önce: "aynı takvim ayı, ±14 gün" bir ayın içinde neredeyse boş pencere bırakıyordu); 5. 2 × maliyet > 0 ve en iyi 5 olay çıkınca ortalama > 0; 6. 2024–2026 ortalaması > 0.
Betimleyici: yıl kırılımı, medyan / isabet, T → T + 1 saat (bizim alamadığımız) ve T + 1 saat → çıkış yolları, F1 ile günlük MTM korelasyonu,
sepete küçük ağırlıkla katkı.

## Araç
`tools/announce_events.py` (+ `tests/test_announce_events.py`). `RESULTS_announce_events.md`, `raw/announce_events.json`, `raw/events.csv`.
Defter: `ANN_KRW_LIST_FADE`, `ANN_CAUTION_SHORT`, `ANN_DELIST_SHORT` (posthoc değil).

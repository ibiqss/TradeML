# Birleşik bağlam çalışması — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/combo_context_study.py`. BTC/ETH/SOL, veri 2022-01-01'den (öncesi yok).
Kaynaklar (2022'den kesintisiz olanlar): refresh_20261011 perp 1h (OHLCV, taker), spot 1h, funding, OI 1h, metrics 5m
(top-trader / global long-short, taker L/S), premium index 1h; newdata_20261012 Coinbase 1h, Deribit DVOL 1h, Bybit OI/funding,
stablecoin arzı (D günü değeri D+1 00:00'dan sonra). Dışarıda: aggTrades/bookdepth/ETF (kapsam 2022'de eksik).

## Özellikler (karar anı t = 4 saatlik kapanış; yalnız kapanışı ≤ t olan veri)
Fiyat: getiri 4h/24h/72h/7g/28g; TSMOM skoru (7/14/28/56 g); rv24h/rv30g, rv7g/rv90g; 20 g zirve/dip uzaklığı (vol birimi); hacim 24h z.
Akış: taker alış oranı 4h/24h; delta oranı 24h.
Pozisyonlanma: son funding, 7 g funding toplamı ve z; OI değişimi 4h/24h/72h ve z; top-trader L/S oranı z ve 24h değişimi;
global L/S oranı z; taker L/S hacim oranı 24h.
Basis: premium index 24h ort. z; perp/spot − 1 24h ort. z.
Borsalar arası: Coinbase primi 24h ort. z; Bybit OI 24h değişimi; Bybit − Binance funding farkı.
Piyasa: BTC 24h/7g getirisi ve TSMOM; coin − BTC 7 g getirisi. Opsiyon: DVOL (SOL için BTC) 90 g yüzdeliği, 24h değişimi, DVOL − rv30g.
Likidite: stablecoin 7 g / 30 g büyümesi. Takvim: saat, haftanın günü.
z = son 90 gün (en az 30 gün) üzerinden.

## A — Mekanizma durumları (her biri birden çok kaynağı aynı anda şart koşar)
| kod | durum | koşullar (hepsi) | yön |
|---|---|---|---|
| S1 | Kalabalık long | funding z ≥ 1.5, OI 72h z ≥ 1, 72h getiri z < 0.5 | SHORT |
| S2 | Kalabalık short | funding z ≤ −1.5, OI 72h z ≥ 1, 72h getiri z > −0.5 | LONG |
| S3 | Kapitülasyon + emilim | 24h getiri z ≤ −2, OI 24h z ≤ −1.5, son 4h taker alış oranı 30 g medyanının üstünde | LONG |
| S4 | Short squeeze tükenişi | 24h getiri z ≥ 2, OI 24h z ≤ −1.5, funding z ≥ 1 | SHORT |
| S5 | Sağlıklı trend geri çekilmesi | TSMOM ≥ 0.5, 24h getiri z ≤ −1, funding z ≤ 0, OI 24h z ≤ 0 | LONG |
| S6 | Spot öncülüğünde yükseliş | 24h getiri > 0, Coinbase primi z ≥ 1, perp/spot basis z ≤ 0.5, stablecoin 30 g büyümesi > 0 | LONG |
| S7 | Kaldıraç öncülüğünde yükseliş | 24h getiri z ≥ 1, premium index z ≥ 1.5, funding z ≥ 1, Coinbase primi z ≤ 0 | SHORT |
| S8 | Sıkışmadan akışlı kırılım | rv7g/rv90g son 365 g'ün alt %20'sinde, DVOL yüzdeliği ≤ 30, |4h getiri| z ≥ 2, taker oranı aynı yönde (>0.5 yukarı / <0.5 aşağı) | kırılım yönü |
Ufuk 24h ve 72h (16 test). Aynı coinde tetiklenme sonrası ufuk boyunca yeni olay yok. Giriş t kapanışı, çıkış t+H kapanışı;
net = yön × getiri − 20 bps − funding; fazla = yön × (getiri − aynı pencerede coinin koşulsuz ortalama H getirisi).
t = olay ortalaması / güne göre kümelenmiş SE (fazla getiri). Geçme: BH q ≤ 0.10 (16 test), fazla ve net getiri
H1 (2022-03 → 2024-07) ve H2 (2024-07 → 2026-10) ikisinde de > 0, her yarıda ≥ 15 olay.

## B — LightGBM walk-forward (etkileşimleri model bulur)
Hedef: coinin 24h (B24) ve 72h (B72) ileri getirisi (2 test). Tek havuz modeli, coin kategorik özellik.
Sabit hiperparametre: num_leaves 15, min_data_in_leaf 200, learning_rate 0.03, 300 tur, feature_fraction 0.8,
bagging_fraction 0.8 (her 1), lambda_l2 1.0, seed 20261012. Genişleyen pencere; ilk tahmin ayı 2023-01; her ay yeniden eğitim;
hedefi test ayının başlangıcına taşan eğitim satırları atılır (purge = ufuk).
İşlem: her 4 saatte tahmin > eğitim tahminlerinin %80'liği → +1, < %20'liği → −1, arası 0; 4 saat tutulur, sonra yeniden karar.
1x notional, 10 bps/taraf, funding; 3 coin eşit; saatlik PnL → günlük.
Geçme (hepsi): (1) piyasaya karşı alpha NW t ≥ 2 (2023-01 → 2026-10); (2) alpha ve Sharpe 2023-01 → 2024-11 ve
2024-11 → 2026-10 ikisinde de > 0; (3) permütasyon null: her eğitim setinde hedef ay içinde karıştırılır, 20 çekiliş;
gerçek alpha t hepsinden büyük. Rapor: aylık IC, özellik önemi, en güçlü SHAP etkileşim çiftleri (yalnız betimleme).
Geçen olursa motor adımına (run_economic_engine) aday; geçmeyen ayarlanıp tekrar denenmez.

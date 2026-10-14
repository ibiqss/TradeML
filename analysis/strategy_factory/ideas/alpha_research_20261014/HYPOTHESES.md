# Yeni alpha araştırması — ilk 3 hipotez (2026-10-14, araştırma başlamadan önce)

Ayrı çalışma. Kapı mimarisi değişmez; staged kapı kullanılır. Bütün tarihsel pencereler (2022-03 → 2026-10) önceden incelendi:
buradaki her sonuç en fazla DISCOVERED / VALIDATION_SUPPORTED olabilir, asla teyit değildir. Umut veren aday ancak dondurulup yeni bir
forward kilidine ve yıllık bütçenin araştırmaya ayrılan 0.02'lik kısmına girerek teyit edilebilir. Seçim kaynağı:
`candidate_landscape_20261014/candidate_landscape.json` (444 tutulan aday → 49 mekanizma).

Ortak protokol (üç hipotez için aynı, sonuçtan önce sabit):
- Veri refresh_20261011 + newdata_20261012 + usdtusd_20261012; BTC/ETH/SOL; 2022-03-01 → 2026-10-11; 1 saatlik karar, giriş bir sonraki açılış.
- Maliyet 20 bps gidiş-dönüş + gerçek funding; maliyet stresi 30 ve 40 bps.
- Belirsizlik: olay netleri, çakışan tutma pencereleri (herhangi bir coin) tek küme → küme-robust SE; etkin n = küme sayısı.
- Keşif: mevcut 81 noktalı ızgaranın TAMAMI (yeni parametre yok); plato payı = net > 0 olan nokta oranı; seçilen nokta = alt sınır
  (ortalama − 1·SE) en yüksek plato ortancası; sayım kapısı yok.
- Doğrulama (görülmüş tarih, yalnız tutarlılık): yıllık kronolojik katlar (2022, 2023, 2024, 2025, 2026), en büyük 1/3/5 küme çıkarma,
  rejim eşli rastgele giriş null'u (1000), coin kırılımı; staged validation_status yalnız z ≤ −1'de FAILED.
- Ölçüt: staged DISCOVERED + doğrulama FAILED değil + en büyük 3 küme çıkınca net > 0 + 30 bps'te net > 0 → "forward adayı".

## H1 — Zorunlu satış / kapitülasyon dönüşü (forced_flow_reversal)
Mekanizma: yüksek oynaklıkta sert düşüş + OI çöküşü (zorla kapanan pozisyonlar) fiyatı adil değerinin altına iter; satış baskısı bitince
geri dönüş. Kanıt durumu (tanı): K3 81/81 nokta görülmüş test penceresinde pozitif (medyan +527 bps) ama legacy "≥ 30 eğitim işlemi"
yüzünden hiç seçilmedi; forced_selling_rebound 72s 388 olay / 192 küme +65 bps, null p 0.005; combo S3 +174 bps (t 1.1).
Test: K3 ızgarası (tools/playbook_param_wf.py tanımı) + aynı aile için birleşik tanım (forced_selling 72s); iki tanımın olay örtüşmesi raporlanır.

## H2 — Sahte kırılım tuzağı, iki yönlü (failed_breakout_reversal: K5 + K6)
Mekanizma: 20 günlük seviyenin kısa süreli aşılması stop/likidite toplar; kaldıraç veya funding aşırılığıyla birlikte geri dönüş.
Kanıt durumu: K6 57/81 tutuldu (z ortanca 1.44), K5 12/81; ikisi de legacy sayım filtresiyle seçilmedi; görülmüş test penceresinde ızgaranın
%65 / %71'i pozitif. Olay sayısı küçük → K5 ve K6 aynı ızgara indeksinde birleşik (iki yönlü) değerlendirilir.

## H3 — Spot öncülüğünde kırılım (spot_led_flow: K4)
Mekanizma: Coinbase spot primi pozitifken (USDT düzeltmeli) 20 g zirve kırılımı, kaldıraç değil spot talep tarafından sürüklenir ve devam eder.
Kanıt durumu: en geniş plato (74/81 tutuldu, 54 DISCOVERED, z ortanca 1.46); legacy seçilen nokta eğitim +316 → görülmüş test +106 bps (t 0.8);
ızgaranın %73'ü testte pozitif. CROWD ile mekanizma farklı (pozisyonlanma değil spot akış) → korelasyon ayrıca ölçülür.

Öncelik dışı bırakılanlar (gerekçe): K1, K7, K8, K10, K11, K12, K14 ve indikatör kuralları — görülmüş test penceresinde ızgara medyanı negatif
veya brüt/maliyet < 2; intraday hücreleri ve crowd_5m — maliyete çok yakın; K2 ve CROWD — zaten forward teyit sırasında.

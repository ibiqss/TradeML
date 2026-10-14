# Alpha doğrulama yürütmesi E1–E4 — sonuçlar (2026-10-14; tarihsel tanı, yeni OOS değil)

Plan: PLAN.md (commit d8d9fad5, sonuçtan önce). Araç `tools/alpha_validation.py {e1,e2,e3,e4}`; ham JSON'lar bu klasörde.
Bütün pencereler önceden incelenmişti; buradaki hiçbir sayı yeni kanıt değildir. Strateji parametreleri dondurulmuştu.

## E1 — CROWD_MA200 ayrıştırması (e1_crowd_attribution.json)
Yeniden üretim birebir (maks fark 0; +363.9% / +51.4%).
| | seçim | test (11 ay) | tam |
|---|---|---|---|
| CROWD toplam / Sharpe | +364% / 1.42 | +51.4% / 1.41 | +602% / 1.42 |
| eşit riskli hep-short | −63% / −0.65 | +10.5% / 0.52 | −59% / −0.44 |
| eşit riskli SMA200 trend | +23% / 0.34 | +18.5% / 0.75 | +46% / 0.42 |
| ort. net maruziyet (brüt ~0.51) | +0.04 | −0.07 | +0.02 |
| koşulsuz beta (t) | 0.00 (0.06) | −0.23 (−2.11) | −0.03 (−0.64) |
| çöküş günü betası / o günlerde ort. net maruziyet | −0.56 / −0.08 | −1.81 / −0.41 | −0.56 / −0.17 |
| çöküş günlerinin (piyasanın en kötü %5'i) CROWD toplamındaki payı | %31 | **%122** | %55 |
| artımlı alpha (piyasa + trend sonrası), yıllık % (NW t) | 44.4 (2.62) | 37.0 (1.18) | 44.6 (2.95) |
| trend betası (t) / açıklanan ortalama getiri payı | 0.09 (1.71) / %6 | **0.32 (3.51) / %26** | 0.12 (3.01) / %7 |
| zamanlama null'u p (ortak kaydırma / run karıştırma) | 0.006 / 0.000 | 0.052 / 0.052 | 0.003 / 0.000 |
| en iyi 5 gün çıkarılınca | +168% | **+0.3%** | +282% |
| blok bootstrap %90 GA: Sharpe | [0.61, 2.17] | [−0.37, 2.92] | [0.68, 2.11] |
| blok bootstrap %90 GA: artımlı alpha yıllık % | [16, 70] | [−15, 81] | [18, 69] |
Okuma: tam dönemde CROWD piyasa ve trend faktörleriyle açıklanmıyor (artımlı alpha t ~3, zamanlama null'u p < 0.01) ve
net maruziyeti ortalamada ~0. Ama test penceresinde getirinin tamamından fazlası çöküş günlerinden geliyor (çöküş dışı günler
net negatif), trend faktörü getirinin ~%26'sını açıklıyor ve hiçbir test istatistiği %5'te anlamlı değil. Tam dönem sonucu
seçim döneminin ağırlığını taşıyor; o dönem çoklu aramanın içinden seçildi.

## E2 — Nadir olaylar (e2_rare_events.json, olay defteri e2_event_ledger.csv)
Yeniden üretim birebir (S8 40 / +231.6; K2+C4 53/+351 ve 57/+234; K2 72 24/+420, 33/+114; C4 40/+127).
| aday | olay | bağımsız küme | ort. net bps (medyan) | küme t | küme bootstrap %95 GA | en iyi 1/3/5 küme çıkınca ort. net | rejim eşli null p |
|---|---:|---:|---|---:|---|---|---:|
| S8 72s | 40 | 32 | +232 (+91) | 2.01 | [26, 477] | +153 / +55 / +17 | 0.003 |
| S8 24s | 41 | 33 | +57 (+50) | 0.75 | [−90, 206] | +18 / −42 / −74 | 0.052 |
| K2+C4 (K2 168s) | 110 | 77 | +290 (−76) | 2.69 | [98, 514] | +219 / +158 / +106 | 0.000 |
| K2 72s | 57 | 45 | +243 (−29) | 1.96 | [31, 504] | +169 / +69 / +24 | 0.000 |
| C4 72s | 74 | 53 | +159 (−40) | 1.99 | [12, 316] | +120 / +64 / +22 | 0.007 |
Okuma: hepsi sağ kuyruklu (medyan işlem çoğunda negatif); S8, K2 ve C4 tek başına en iyi 5 küme çıkınca ~0'a iniyor.
Yalnız K2+C4 ortak defter en büyük 5 küme çıkarıldıktan sonra da +106 bps tutuyor. Rejim eşli rastgele girişler hiçbirine yaklaşmıyor
(giriş zamanlaması bilgi taşıyor), ama bağımsız küme sayısı 32–77 ve dönemler önceden görülmüş.

## E3 — Yürütme (e3_execution.json)
- 10 bps/taraf = 5 bps Binance VIP0 taker ücreti (dış bilgi; validation_harness ile aynı oran) + 5 bps varsayımsal kayma. Ölçülmüş spread yok.
- Derinlik (en zayıf taraf, saat içi minimum, medyan): ±%1 bandı BTC ~$98M, ETH ve SOL daha düşük; ±%0.2 yalnız 2026'da (%19.5 kapsama),
  BTC $25M, ETH $10.5M, SOL $2.7M. 1M$ özsermaye, coin başı 1/3 → SOL'de ±%0.2 derinliğin ~%12.5'i; BTC'de %1.3.
- Corwin–Schultz 5m vekili (ölçüm değil): medyan BTC 1.8, ETH 2.8, SOL 5.0 bps.
- Maliyet duyarlılığı (test toplam / Sharpe): CROWD_MA200 RT10 +56.2/1.50, RT12 +55.2, RT15 +53.8, RT20 +51.4/1.41, RT40 +42.2/1.22.
  TOP_FOLLOW RT10 +24.8, RT20 +23.5. Olay adayları RT'ye duyarsız (S8 72s RT10 +242 → RT40 +212 bps).
  crowd_5m en iyi hücre (W288 k3 H144) test: RT10 +8.3, RT12 +6.3, RT15 +3.3, RT20 −1.8 bps.
- Sabit ağırlık varsayımı: gün içi kayan pozisyonla CROWD seçim +364 → +347%, test +51.4 → +49.7%, Sharpe 1.42 → 1.41;
  turnover 65 → 69 özsermaye/yıl. Etki küçük.

## E4 — Keşif gücü (e4_power.json; 1000 çekiliş/seviye günlük, 500 olay)
Günlük aile (24 hücre, plateau, kabul A = seçim t ≥ 2 ve test > 0):
| gerçek Sharpe | kabul A ampirik | teorik | doğru kuralla kabul (±1 adım) | seçim t ≥ 2 | test > 0 |
|---|---:|---:|---:|---:|---:|
| 0 (null) | 0.035 | — | 0.001 | 0.076 | 0.403 |
| 0.5 | 0.147 | 0.102 | 0.074 | 0.233 | 0.576 |
| 1.0 | 0.403 | 0.389 | 0.273 | 0.491 | 0.796 |
| 1.5 | 0.685 | 0.750 | 0.543 | 0.762 | 0.902 |
| 2.0 | 0.908 | 0.941 | 0.768 | 0.934 | 0.971 |
- Null'da aile başına yanlış kabul %3.5; 20 ailelik kampanyada en az bir yanlış kabul %43 (simülasyon), 180 ailede ~%100.
- Plateau doğru hücreyi tam olarak nadiren buluyor (Sharpe 1'de %8); kabullerin bir kısmı komşu/yanlış hücreden.
- Olay ailesi (~44 olay): combo A kuralıyla doğru hücre geçişi 50 bps'te %5, 100'de %15, 200'de %43, 400'de %88;
  "≥ 100 işlem" kapısı her seviyede %0 (bu örneklemde yapısal olarak geçilemez).
Okuma: ampirik güç teoriyle uyumlu; zincirde ek gizli güç kaybı yok. Sorun kapının kendisi: Sharpe ≤ 1 sinyallerin çoğunu eliyor,
aynı anda çok aileli kampanyalarda yanlış kabul kontrolü de yok.

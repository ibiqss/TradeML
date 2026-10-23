# Kapı denetimi (F5, öne alındı) — ön kayıt (2026-10-19, sonuçlardan önce)

Kullanıcı: "Kapılar ve strateji üretimindeki temel hatalar: testler sıkı mı normal mi, edge mi öldürüyoruz, abartıyor muyuz? Baktın ama tam bakmadın."
Araç `tools/gate_audit.py` (research_core ile; gerçek takvim, gerçek CROWD-F1 / K2C4 / TREND_LONG serileri).

## A. Kapı ailelerinin gücü ve yanlış pozitifi (yapay, gerçek kalitesi bilinen adaylar; 1000 tekrar; kalın kuyruk t(4))
Aileler (son 10 günün planlarında fiilen kullanılan kurallar):
- G1 TEK BAŞINA SİNYAL (options, macro, whales, newdata3, gamma, daily/weekly xs): seçim Sharpe ≥ 0.7; iki yarı > 0; test > 0; şans testi p ≤ 0.05;
  N test üzerinde Holm ≤ 0.10 (N = 2 ve 16; diğer N−1 test boş); CROWD-F1 ile seçim korelasyonu < 0.3; %30 ağırlıkla CROWD'a eklenince seçim Sharpe artıyor.
- G2 İŞLEM KURALI (money_flow, market_story, liquidity_sweep, breakout15m): ≥ 30 işlem; işlem başı net > 0 ve gün kümeli t ≥ 2; iki yarı > 0; test > 0;
  rastgele giriş p ≤ 0.05; Holm (N = 4 ve 24). Yılda 40 işlem, işlem başı getiri t(4).
- G3 CROWD ÜSTÜ KATMAN (filtreler, boyut, çıkışlar, risk katmanı): risk eşitli seçim ≥ M + 0.05 VE test ≥ M + 0.05 VE iki yarı M'nin yarısından düşük değil.
  Model: varyant = gerçek CROWD-F1 + bağımsız aktif getiri (oynaklık oranı k = 0.3 ve 0.6); gerçek Sharpe kazancı δ ∈ {0, 0.05, 0.1, 0.2, 0.3}.
- G4 PORTFÖY EKLEME: üçlüye eşit risk eklemede seçim VE test ≥ +0.05 (önceki ölçüm tekrar, aynı motorla).
- G5 LİKİDASYON (16 ay; KURMA 2025-06-28 → 2026-02-28, TEST 2026-03-01 → 2026-10-14): katman, her iki dönemde ≥ temel + 0.05.
Rapor: her ailede gerçek kalite → geçme oranı; alt koşulların tek tek geçme oranı ve "yalnız bu koşul yüzünden kalan" payı (diğerlerini geçip bunu geçemeyen).

## B. Test döneminin yıpranması
Son 11 ayı (2025-11 → 2026-10-14) kullanan plan ve test sayısı (PLAN / RESULTS dosyalarından sayılır). Aynı test dönemine K bakışta, gerçek kalitesi
sıfır olan en iyi adayın beklenen test Sharpe'ı raporlanır.

## C. Ölçekli karar (bu belgeyle sabit; A'dan sonra değiştirilmez)
- KABUL: ailenin bugünkü kuralı (değişmez).
- PAPER-İZLEME: (i) tüm dönem (seçim + test, tek havuz) tek yönlü p ≤ 0.10, aile içinde Benjamini–Hochberg ile (q = 0.20); katman / portföy için
  havuzlu kazanç ≥ +0.05; (ii) seçim yarıları ve test ayrı ayrı negatif değil (Sharpe ya da kazanç ≥ 0); (iii) mekanizma önceden yazılmış.
- RED: ikisi de değil.
PAPER-İZLEME kuralı A'daki aynı simülasyonda ölçülür; yanlış pozitifi aile başına ≤ %10 değilse kullanılmaz ve bu belgeye not düşülür.

## D. Kıl payı elenenlerin yeniden değerlendirilmesi
research_core ile, gerçek ücret profili (REAL_USDT_BNB): C1, C1a (likidasyon), C3D katmanı, IN_LONG + TREND karışımı, R2 (günlük σ-stop),
S2 (sıkışma destekli trend), F1B, B (DVT) ve son 10 gün RESULTS dosyalarında seçim Sharpe'ı ≥ 0.5 olup elenen her tek başına aday.
Her biri için: tek başına dönemler, korelasyonlar, üçlüye ekleme kazancı, ölçekli karar. PAPER-İZLEME çıkanlar yalnız paper önerisidir; canlı yok.

## Ek D2 (2026-10-23, sonuçtan önce): IN_LONG portföy kazancının kontrolü
money_flow (a942be18) IN_LONG'u reddetmişti: aynı ay rastgele long girişleri işlem başına aynı getiriyi veriyor (MACRO 72 s null p 0.247).
D bölümündeki portföy kazancı (+0.20) bu kontrolü içermiyordu. Test (`tools/in_long_null.py`): her IN_LONG işlemi aynı coin'de, aynı ayda
rastgele bir 4 saatlik karar anına taşınır (aynı tutma, aynı sayı), 300 tekrar; TREND_LONG karışımının üçlüye göre tüm dönem Sharpe kazancı
hesaplanır. Ayrıca "STAB > 0 iken sürekli long" (zamanlamasız rejim) bacağı aynı karışımla ölçülür.
Karar: gözlenen kazanç rastgele kopyaların %95'inden yüksekse (p ≤ 0.05) IN_LONG'un zamanlaması değer katıyor; değilse kazanç rejim / piyasa
yönünden gelir ve IN_LONG paper adayı olmaz (rejim bacağı ayrıca raporlanır, aday sayılmaz).

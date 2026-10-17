# ABD piyasası bağımsız edge taraması — ön kayıt (2026-10-17, sonuçlardan önce)

Amaç: kriptodan (CROWD'dan) bağımsız, ETF ile işlenebilir, günlük–aylık ufuklu edge. Veri `data/snapshots/us_markets_20261017` (Yahoo
günlük OHLC + düzeltilmiş kapanış, CBOE, CFTC, FINRA, FRED). Araç `tools/us_edge_screen.py`. Uzun geçmiş bilinçli olarak kullanılır.

## Dönemler
Seçim 2000-01-03 → 2015-12-31 (bir varlık daha geç başlıyorsa onun ilk gününden). **Test 2016-01-04 → 2026-10-16: seçim bitene kadar
hiç bakılmaz**; her ailede yalnız seçimde seçilen hücre testte raporlanır (ızgaranın test sonuçları sonradan gösterilir ama seçimi değiştirmez).

## Yürütme ve maliyet
Karar t günü kapanışında (o gün bilinen veriyle), uygulama t+1 açılışında; getiri açılıştan açılışa (düzeltilmiş açılış = açılış × düzeltilmiş
kapanış / kapanış). Gece stratejisi istisna: kapanışta al, ertesi açılışta sat. Maliyet taraf başına: SPY/QQQ/IWM/sektör ETF 2 bps, TLT/IEF/GLD/
EFA/EEM/HYG 3 bps, SVXY 10 bps. Boştaki nakit risksiz faiz kazanır (^IRX); bütün ölçümler risksiz faiz üstü (excess). Short yalnız TSMOM'da,
ödünç maliyeti yıllık %1.

## Aileler (ızgara ≤ 3–6 hücre)
1. TREND_SPY — SPY kapanış > SMA(N) ise long, değilse nakit. N ∈ {100, 150, 200}.
2. TSMOM — SPY, QQQ, TLT, GLD, EFA, EEM; her biri işaret(getiri) ile long/short, varlık başı %10 yıllık oynaklık hedefi (63g), eşit risk.
   Geriye bakış ∈ {12 ay, ort(1, 3, 6, 12 ay)}.
3. SECTOR_MOM — 9 SPDR sektör (XLK XLF XLE XLV XLY XLP XLI XLU XLB, 1998-12'den); ay sonunda L aylık getiride en iyi 3, eşit ağırlık. L ∈ {3, 6, 12}.
4. VIX_CARRY — VIX / VIX3M < x ise SVXY long, değilse nakit. x ∈ {0.90, 0.95, 1.00}. (SVXY 2011-10'dan; 2018'den beri −0.5x.)
5. OVERNIGHT — her gün kapanışta al, açılışta sat (taraf başı 1 bps). Varlık ∈ {SPY, QQQ, IWM}.
6. TOM — ayın son K günü + ilk 3 işlem günü SPY long, kalan nakit. K ∈ {1, 2, 4}.
7. MR_RSI2 — SPY kapanış > SMA200 ve RSI(2) < r ise long; RSI(2) > 70 olunca çık. r ∈ {5, 10, 20}.
8. VOL_MANAGED — SPY ağırlığı = hedef oynaklık / 21 günlük gerçekleşen, en çok 2x. Hedef ∈ {%10, %15, %20}.
9. CREDIT — HYG/LQD oranı SMA(N) üstündeyse SPY long, değilse nakit (2007'den). N ∈ {50, 100, 200}.
10. PUTCALL — equity put/call 10 günlük ortalamasının 252 günlük z'si > z0 ise SPY long H gün (korku → al), kalan nakit. (z0, H) ∈ {(1, 5), (1, 10), (1.5, 10)}.
11. BOND_EQ — ay sonunda SPY ile TLT'den L aylık getirisi yüksek olanı tut. L ∈ {1, 3, 6}.
(FOMC öncesi ailesi takvim 2022'den başladığı için bu taramada yok.)

## Ölçüm ve kabul
Alfa = SPY'ın risksiz faiz üstü getirisine karşı günlük regresyonun sabiti (yıllık), t Newey-West (10 gecikme). Her ailede seçim hücresi =
seçimde alfa t'si en yüksek hücre. Seçimden geçme: alfa t ≥ 2.0 ve ızgaranın ≥ 2/3'ünde seçim alfası > 0. KABUL: seçimden geçen ve testte
alfa > 0 ve test alfa t ≥ 1.0 ve seçimden geçen aileler üzerinde test p'lerine Holm ≤ 0.10. Raporlananlar: Sharpe, yıllık getiri, DD, beta,
alfa, işlem/yıl, al-tut SPY ile karşılaştırma, kripto CROWD ile korelasyon (ortak günler).

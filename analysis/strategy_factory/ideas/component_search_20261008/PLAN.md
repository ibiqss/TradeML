# Bileşen arayışı — araştırma planı taslağı (P1, 2026-10-09)

Durum: **TASLAK, kayıt değil; §8 kararları verildi.** Bu belge `research_plan_v2` kaydına girecek
kararları önceden sabitlemek içindir. Hiçbir claim/registration/rapor yoktur;
alpha veya shadow kanıtı değildir. Keşif sonuçları: [README.md](README.md).

## 1. Sorulan tek soru

> BTC/ETH/SOL üzerinde, parametreleri önceden sabitlenmiş 3 bileşenli tek bir
> ortak-cüzdan portföyünün günlük net getirisi, maliyetler ve funding dahil,
> sıfırdan büyük müdür?

Test **portföy düzeyinde tek hipotezdir (M=1)**. Bileşenler tek tek kabul
edilmez; bileşen katkıları yalnız atıf/teşhis olarak raporlanır.

## 2. Veri ve dönemler — dürüst durum

| Alan | Kapsam | Not |
|---|---|---|
| 1h/5m OHLCV | BTC/ETH 2020-01 →, SOL 2020-09 → 2026-10-08 | snapshot `refresh_20261008` |
| 5m mark (stop modeli) | 2023-08-30 → 2026-10-08 | motorun alt sınırı bu |
| Funding BTC/ETH | 2023-08-31 → | SOL 2020-09 → |
| OI/metrics | 2021-12 → | P1'de kullanılmıyor |
| Funding `mark_price` | 2023-10-31'den önce **boş** (3 coin) | settlement saatinin 1h mark açılışıyla türetilmiş girdi; kanonik dosya değişmez |

Kayıtlı 669 registration incelendi: **2023-12-08 → 2026-09-21 aralığının
tamamı daha önce görülmüş** (`previously_seen=true`, 312 kayıt 2024-09-21 →
2026-09-21'i kullanmış). Eski turlar farklı mekanizmalar test etse de dönem
görülmüş sayılır; yeni lockbox diye sunulamaz.

Sonuç: elimizde **dokunulmamış tek veri, bundan sonra gelecek veridir.**

| Dönem | Tarih | Rol | previously_seen |
|---|---|---|---|
| Keşif | 2021-01-01 → 2023-08-31 | yalnız OHLCV event study; parametreler buradan | true |
| Train | 2023-09-01 → 2023-11-30 | ısınma + motor/maliyet kalibrasyonu, seçim yok | false* |
| Evaluation | 2023-12-01 → 2026-09-21 | ana portföy testi (1.025 gün) | **true** |
| Forward F6 / F12 | kayıt + 1 gün → +6 ay / +12 ay | kayıttan sonra gelen veri; tek temiz OOS | false |

\* 2023-09 → 2023-11 hiçbir kayıtta yok, ama keşif taraması onun hemen öncesini
gördü; train zaten seçim yapmadığı için bu dönem kalibrasyon içindir.

Purge/embargo: en uzun ömür (168 saat taban + continuation sınırı) + 1 mum
giriş gecikmesi → **dönem sınırlarında 10 gün purge, 2 gün embargo.**

## 3. Güç hesabı — neden portföy testi

Günlük net Sharpe testi, tek yönlü α=5%, güç=80%:

| Pencere | Gün | Tespit edilebilir min. yıllık Sharpe | SR=1.0'da güç | SR=1.5'te güç |
|---|---:|---:|---:|---:|
| Evaluation 2023-12 → 2026-09 | 1.025 | **1.48** | 0.51 | 0.81 |
| Yalnız 2025-01 → 2026-09 | 628 | 1.90 | 0.37 | 0.63 |
| Forward 6 ay | 182 | 3.52 | 0.17 | 0.28 |
| Forward 12 ay | 365 | 2.49 | 0.26 | 0.44 |

Okuma: portföyün yıllık net Sharpe'ı ~1.5 değilse evaluation bile ancak yazı-tura
gücünde. Forward lockbox tek başına **yönü** doğrulayabilir (pozitif mi), ama
anlamlılık veremez. Bu yüzden:

- Evaluation'da parametre seçimi **yapılmaz** (trial bütçesi 1); bütün 1.025 gün
  test için harcanır. Train/evaluation ayrımında seçim yapsaydık güç 0.37'ye düşerdi.
- Forward'ın rolü önceden yazılır: "forward net ≥ 0 ve evaluation t ≥ 1.645".

## 4. Bileşenler (parametreler şimdi sabit)

Her bileşenin yanında keşif kanıtının gücü yazılı. Evaluation verisi bakılarak
hiçbir sayı değişmez.

### C1 — Zaman serisi trendi, LONG ve SHORT (ana bileşen)

- **Mekanizma:** kripto vadeli işlemlerde yavaş bilgi yayılımı ve trend takipçi
  akış; 30 günlük getiri yönü devam eder. Keşif: l30d_h72 n=957, 102.6 bps gross,
  t=2.95, 3/3 yıl pozitif; ama 2023'te zayıfladı (18 bps excess).
- **Setup:** `ret_720h = close / close[-720] - 1`; LONG için > 0, SHORT için < 0.
- **Trigger:** 4 saatlik karar ızgarası (`decision_cadence_hours=4`).
- **Confirmation:** |ret_720h| ≥ 0.5 × σ_1h × √720, σ_1h = son 720 saatlik 1h
  getiri std'si (gürültü bandı; sabit, keşifte ayarlanmadı).
- **Invalidation / signal exit:** kapanmış mumda `ret_720h` işaret değiştirirse
  sonraki açılışta çık (`closed_signal_exit`).
- **Exit:** taban ömür 72 saat; sinyal geçerliyse continuation ile 72 saatlik
  uzatma, en fazla 3 uzatma (toplam ≤ 288 saat).
- **Stop:** volatilite ölçekli, 3 × 24 saatlik getiri std'si; 5m mark stop modeli.
- **Sizing:** risk bütçesi; işlem başı planlanan stop riski equity'nin %0.5'i.
- **Giriş:** maker limit, offset 5 bps, TTL 2 mum, maker ücreti 2 bps/taraf.
  Dolmazsa işlem yok (kaçırılan sinyaller raporlanır).

### C2 — Sert düşüş sonrası tepki LONG (çeşitlendirici, zayıf önsel)

- **Mekanizma:** zorunlu satış/likidasyon sonrası likidite sağlayıcı primi.
  Keşif: down_shock_long h24 n=352, 72.1 bps gross, t=1.06, 2/3 yıl; h6 t=1.75.
  Simetriği (up-shock short) kaybetti; bu yüzden **yalnız LONG.**
- **Setup:** 1h `close/open - 1 ≤ -3 × σ_720h` (σ bir önceki muma kadar).
- **Confirmation:** hacim / 720 saatlik medyan hacim ≥ 3.
- **Trigger:** setup mumunun kapanışı (cadence 1h).
- **Exit:** 24 saat sabit; signal exit yok.
- **Stop:** 2 × σ_24h volatilite stopu.
- **Sizing:** stop riski %0.25 (C1'in yarısı; kanıt zayıf).
- **Giriş:** taker (tepki hızlı, maker beklemek mekanizmayı kaçırır).

### C3 — (Faz 2, P1'e girmiyor) Göreli momentum çifti

ETH/BTC ve SOL/BTC oranının 30 günlük momentumu, bağlı bacaklarla (linked legs).
Keşifte çift geri dönüşü sistematik kaybetti (0/3 yıl); tersini almak sonradan
yön çevirmek olur. Ayrıca bağlı bacaklar C1 ile aynı sembolde çakışıyor:
sembol başına tek net pozisyon olduğundan C1 açıkken çift açılamaz. **Ayrı
önkayıtlı hipotez** olarak P1 sonucundan sonra ele alınır.

Funding carry de P1 dışında: yüksek funding'e karşı short keşifte −226 bps
kaybetti (n=94). Pozitif beklentili, trendle düşük korelasyonlu bir bileşen
henüz yok; P1 esasen **momentum ağırlıklı bir kitaptır**, bunu raporda açık
yazarız.

## 5. Portföy sözleşmesi

- Şema: `tradebotu_rule_portfolio_v3`, bileşenler: `C1_LONG`, `C1_SHORT`, `C2_LONG`.
- Öncelik: `C1_LONG > C1_SHORT > C2_LONG` (sembol başına tek net pozisyon;
  C1_LONG ve C1_SHORT setup'ları zaten karşılıklı dışlayıcı).
- Cüzdan: tek USDT cüzdan, başlangıç 10.000 USDT (MTM/MC sermayesiyle aynı);
  profil `fixed_margin_mark_stop_cash_funding_v2`, işlem başı marjin 1.000 USDT,
  5x, kapanış rezervi 10 USDT, `max_positions=3`.
- Giriş limitleri (admission, motor bu oranları %100 ile sınırlar):
  net yönlü maruziyet ≤ %60 equity; C1 brüt ≤ %60 ve açık stop riski ≤ %3;
  C2 brüt ≤ %30 ve açık stop riski ≤ %1.
- Profil seviyesindeki toplam açık stop riski (%10) **kalıcı cüzdan durdurma**
  eşiğidir, giriş limiti değil. Smoke'ta %3 seçilince kârdaki pozisyonların stopa
  mesafesi büyüdüğü için cüzdan kalıcı durdu; bu yüzden durdurma eşiği girişten ayrı.
- Boyut: risk/stop sizing sonucu pozisyon başı ~%4–5 equity notional; brüt
  maruziyet tipik %10–15. Getiri ölçeği düşük, Sharpe testi ölçekten bağımsız.
- Maliyet: taker 5 bps + slippage 5 bps / taraf; maker 2 bps; stres senaryosu 2×.

## 6. Başarı, yanlışlama ve raporlama

Önceden yazılı karar kuralı:

- **Destek:** evaluation günlük net t ≥ 1.645 **ve** forward 12 ay (F12) net ≥ 0
  **ve** 2× maliyet stresinde evaluation net > 0.
- **Ret:** evaluation t < 1.645 veya F12 net < 0 veya F6 erken durdurma (§8). Ret halinde parametre
  oynatıp tekrar denenmez; yeni hipotez yeni kayıt ister ve dönem görülmüş sayılır.
- **Ek teşhis (karar değil):** bileşen başına net katkı, günlük PnL korelasyonu,
  yıl bazında net, coin bazında net, maker dolma oranı, PSR, DSR (efektif deneme
  sayısı = tüm geçmiş turlar dahil).
- 16 kapılı rapor matrisi aynen doldurulur; eksik kanıt `NOT_VALIDATED` kalır.
  Bu plan shadow izni üretmez; `pipeline_freeze` aktif.

## 6b. (a) adımı sonucu — program JSON'u ve train-penceresi smoke (2026-10-09)

Dosyalar: `p1/portfolio_p1.json`, `p1/program_c1_long.json`,
`p1/program_c1_short.json`, `p1/program_c2_long.json` (`p1/build_p1.py` üretir).
`validate_program` dördünü de geçiyor. Smoke yalnız **2023-09-01 → 2023-12-01**
verisini yükledi (`p1/smoke_p1_train_window.py`); evaluation verisine
dokunulmadı. Bu bir trial veya kanıt değildir, yazılım kontrolüdür.

- 15 işlem, üç bileşen de işlem açtı; açık pozisyon kalmadı, cash eşleşiyor.
- Bağımsız oracle: 0 uyuşmazlık (15 kapanmış sonuç, 13 sinyal-yaşam döngüsü,
  13 maker giriş, 15 limitli giriş karşılaştırıldı).
- 13/13 maker giriş doldu (offset 5 bps, TTL 2). Forward'da dolma oranı ayrıca izlenir.
- C1 pozisyonlarının çoğu 288 saatlik tavana kadar tutuldu ve hemen yeniden
  girildi; tavan başına bir ekstra çıkış/giriş maliyeti var. Parametre sabit kalır.

Smoke'un bulduğu ve düzeltilen yazılım sorunları (regresyon testleriyle):

1. v3 portföyde bileşenler kendi karar ızgarasını tutamıyordu (C1 4h, C2 1h);
   artık yalnız gecikme/receipt ortak, `decision_cadence_hours` bileşene ait.
2. Oracle, cüzdan durdurması (ve bağlı-bacak çıkışı) aynı kapanışta pozisyonu
   kapatınca o kapanışın sinyal-çıkış kararını bekliyordu; motor doğru olarak
   karar üretmiyor. Oracle düzeltildi.
3. Oracle açık bacakları ham açılışla, motor mark açılışıyla değerliyordu; gerçek
   veride ~1e-4 fark uyuşmazlık veriyordu. Oracle artık mark'ları alıyor.

## 7. Kayıttan önce gereken kod işleri (bakımcı)

Kayıt kaynak dosyalarının hash'lerini kilitler. Bu işler kayıttan sonra
yapılırsa kayıt geçersizleşir ve yeni ID gerekir; bu yüzden **önce kod, sonra
kayıt.** Sıra: (a) C1/C2 blueprint + program JSON'u, `validate_program` ile
doğrulama → (b) aşağıdaki kod işleri → (c) `research_plan_v2` + fizibilite →
(d) `register`.

1. **Portföy hipotezini kapıya bağlamak.** `portfolio_hypothesis` şu an
   `DIAGNOSTIC_NOT_GATE`. Rapor zincirine portföy günlük t-istatistiğini
   birincil hipotez olarak bağlayan bir kapı/kanıt türü gerekiyor.
2. **Günlük getiriye dayalı fizibilite.** `research_feasibility`
   (`train_only_power_cost_planning_v1`) işlem bazlı; portföy için günlük Sharpe
   tabanlı bir yöntem (bu belgedeki §3 hesabı) eklenmeli.
3. **Forward lockbox akışı.** Kayıttan sonra gelen veriyi indirip aynı kayıtlı
   programla yalnız-veri replay'i (shadow değil). Küçük indirme: 3 coin × 1h/5m
   OHLCV + 5m mark + funding, aylık birkaç MB.
4. İfadeler kontrol edildi: `pct_change`, `rolling_std`, `rolling_median`, `lag`
   mevcut; C1/C2 yeni primitive istemiyor.

## 8. Kararlar (kullanıcı, 2026-10-09)

1. **Şimdi kaydedilir.** Evaluation görülmüş dönem olarak işaretlenir; temiz
   kanıt forward'dır. Kayıt verinin gelmesinden önce olmalı, bu yüzden beklenmez.
   Forward başlangıcı sabit tarih değil: **kayıt anından sonraki ilk tam UTC
   günü.** §2'deki 2026-10-09 yalnız tahmindir.
2. **İki forward bakışı, ikisi de önceden yazılı:**
   - **F6 (ara bakış, 6 ay):** forward net, t ve evaluation ile fark raporlanır.
     Karar yalnız erken durdurmadır: F6 net < 0 **ve** 2× maliyet stresi de < 0
     ise hipotez erken reddedilir. Aksi halde devam; F6 tek başına destek vermez.
   - **F12 (son bakış, 12 ay):** §6'daki destek kuralının forward ayağı F12
     üzerinden okunur (forward 12 ay net ≥ 0).
   - Karşılaştırma: F6 ve F12 arasında yıllık Sharpe, işlem başı net bps,
     bileşen katkısı ve maker dolma oranı yan yana. İki bakış olduğu için F12
     kararı F6 sonucuna göre değiştirilmez; eşikler şimdiden sabit.
3. **C2 P1'de kalır** (karar bana bırakıldı). Gerekçe: hedef çok bileşenli
   portföy ve trendle düşük korelasyon beklenen tek aday bu. Riski C1'in yarısı
   olduğu için sıfır edge çıksa bile portföy gücünü sınırlı sulandırır. Rapor
   ayrıca C1-yalnız atfını gösterir; bu ayrı bir trial değil, teşhistir.

## 9. Sonuç — kayıtlı koşu (2026-10-09)

Kayıt `p1_component_portfolio_20261009_v1` (registered_at 2026-10-09T19:30:38Z,
power-limited: önseldeki güç 0.46). Tek trial `fixed_rules` koşuldu; rapor ve
portföy testi değiştirilemez olarak yayınlandı
(`analysis/research_protocol/reports_v2/p1_component_portfolio_20261009_v1/`).

**Önkayıtlı karar: NOT_SUPPORTED.**

| Dönem | Görülmüş | Gün | Yıllık Sharpe | t | Getiri | Max DD |
|---|---|---:|---:|---:|---:|---:|
| 2023-12-08 → 2026-09-21 | evet | 1018 | 0.54 | 0.90 | 10.8% | −8.2% |
| 2026-09-21 → 2026-10-08 | hayır | 17 | 1.52 | 0.33 | 0.5% | −0.7% |
| Birleşik | — | 1035 | 0.56 | 0.94 (eşik 1.645) | 11.3% | −8.2% |

Cüzdan 10.000 → 11.912 USDT; funding −235 USDT; ortalama brüt maruziyet %11.8.
16 kapıdan `full_pf` FAIL, `ledger_arithmetic`/`minimum_closed_trades`/
`recent_positive`/`holdout_positive` PASS, gerisi NOT_VALIDATED (kontroller koşulmadı).

Betimsel (sonradan bakış, karar değil; bu dönem artık görülmüş sayılır):

- Gerçekleşen katkı: C1_LONG +1.328 USDT (her yıl pozitif), C1_SHORT −26
  (2024 −579, 2025–26 +553; SOL short −566), C2_LONG −24. Bileşen günlük PnL
  korelasyonları ~0.
- Yıllık MTM Sharpe: 2024 0.02, 2025 0.69, 2026 0.90.
- C1 maker girişlerinin 301/301'i doldu (5 bps offset; kuyruk/ters seçim
  modellenmedi, iyimser varsayım). 26 giriş bileşen bütçesine takıldı.
- Keşif penceresindeki 1.83 Sharpe değerlendirmede 0.56'ya düştü; %50 haircut'lı
  önsel (0.91) bile iyimser kaldı.

Kurallar gereği P1 parametreleri bu sonuca bakılarak değiştirilmez. "Yalnız
C1_LONG" gibi bir fikir bu sonuçtan türetildiği için ancak yeni kayıtla ve
**yalnız kayıt sonrası gelen veride** temiz test edilebilir. F6/F12 forward
pencereleri kayıtlı; P1 kararı evaluation ayağında zaten düştüğü için forward
yalnız betimsel izlenir.

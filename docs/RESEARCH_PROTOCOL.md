# TradeBOTU — Tek araştırma ve raporlama protokolü

## Geçerli kurallar — 2026-10-23 (aşağıdaki eski v2 bölümlerinin önüne geçer)

Kaynak: kapı denetimi `analysis/reports/audit_20261019/` (PLAN_gates.md, RESULTS_audit.md F5 ve D2). CROWD / K2C4 / TREND_LONG ve onlara
eklenecek her fikir için geçerlidir.

1. **Ön kayıt.** Plan (mekanizma, kural, dönemler, karar ölçütü) sonuçlardan önce commit edilir. Sonradan seçilen varyant ayrıca etiketlenir;
   kabul alamaz, en fazla PAPER-İZLEME.
2. **Tek çekirdek.** Dönemler, gerçek ücret profili (varsayılan REAL_USDT_BNB), istatistik ve portföy katkısı `tools/research_core.py`'den gelir.
   Her aday için `research_core.contribution` (her bacağa ve üçlüye ekleme) raporlanır; ölçmeden reddedilmez.
3. **Ölçekli karar.**
   - KABUL: ailenin önceden kayıtlı kuralı.
   - PAPER-İZLEME, tek başına sinyal / işlem kuralı: tüm dönem (seçim + test, tek havuz) tek yönlü p ≤ 0.10; aile içinde Benjamini–Hochberg
     q = 0.20; seçimin iki yarısı ve test ayrı ayrı ≥ 0; **tek yönlü (yalnız long ya da yalnız short) sinyallerde aynı coin / aynı ay rastgele
     giriş kontrolü p ≤ 0.10** (yoksa kazanç piyasa yönüdür — IN_LONG dersi).
   - PAPER-İZLEME, katman / boyut / çıkış (bir bacağın varyantı): eşleştirilmiş blok bootstrap ile tüm dönem kazancı ve P(kazanç ≤ 0) ≤ 0.10;
     dönemlerin hiçbiri negatif değil. "+0.05 seçimde ve testte" kuralı tek başına kabul sayılmaz (yanlış pozitifi %11, 16 ayda %22–26).
   - RED: hiçbiri.
4. **Test dönemi.** Son 11 ay (2025-11 → 2026-10-14) ≥ 54 planda kullanıldı; doğrulama seti değil, havuza katılan veridir. Temiz kanıt:
   sunucu paper'ı (2026-10-14'ten), hiç bakılmamış coinler / borsalar, önceden sabitlenmiş kuralla.
5. **Paper ve canlı.** PAPER-İZLEME adayları kuralı sabitlenerek paper'a girer; karar ileriye dönük veriyle verilir. Canlıya geçiş kullanıcı
   kararıdır ve pipeline freeze'e bağlıdır.

### Tek değerlendirme kapısı — 2026-11-09

Yeni adaylar kendi değerlendirme kodunu yazmaz. Önceden kayıt değişmedi: plan sonuçlardan önce commit edilir.

| Rule tipi | Araç |
|---|---|
| Günlük 00:00 kararı, sabit tutma, isteğe bağlı saatlik stop / kâr al / iz süren çıkış | `tools/candidates.py` kaydı + `tools/research_eval.py` (`exit_sim.Exits`) |
| İki bacaklı (spot-perp) | `tools/carry_sim.py` ile günlük net + `research_eval.Ctx.evaluate_series` |
| Portföy ağırlık yöntemleri, risk azaltma | `tools/portfolio_compare.py` (taban: eşit risk) |
| Rejim koşulları | `tools/market_regime.py` (işlem anında bilinen boyutlar) |
| Forward ↔ backtest | `tools/forward_monitor.py` (sonuç inceleme tetikler, kanıt değildir) |

Karar kuralları yukarıdaki 3. maddedir; kapı onları uygular. Bayraklar (`RANDOM_NOT_BEATEN`, `DELAY_FRAGILE`, `CONCENTRATED`, `RECENT_WEAK`, `LOW_DSR`, `LOT_BLOCKED`, `F1_SIDE_CROWDED`) karar değil uyarıdır. Mevcut kaynağın tekrarı `VARYANT` olur, yeni ayak sayılmaz.

Her deneme `analysis/reports/trial_ledger.jsonl` defterine yazılır; deftere girmeyen deneme DSR hesabına girmez. Defter öncesi deneme sayısı 300 varsayımdır.

Desteklenmeyen: gün içi karar veren kurallar, opsiyon ve likidite sağlama simülasyonu.

Aşağıdaki v2 metni tarihsel bağlamdır; yukarıdaki kurallarla çelişirse yukarıdakiler geçerlidir.

Durum: **v2 genel kural hattı / 2026-10-05.** Aktif aday yoktur; eski üçlü
2026-10-02 tarihinde emekliye ayrılmıştır. Bu belge yeni alpha veya eski
stratejilerin yeniden onayı değildir. Her agent strateji çalışmasından önce bu
belgeyi, `AGENTS.md` ve ilgili kayıtlı deney planını okumalıdır.

Güncel bakımcı sırası `RULE_PIPELINE_RUNBOOK.md`, tam yetenek/veri/model sınırı
`DECLARATIVE_PIPELINE.md` içindedir. Yeni genel hat 1h ham OHLCV, kayıtlı v2
finansal profil kullanır. OHLCV program v1/v6 korunur; kayıtlı geniş piyasa
bağlamı program/sepet v2 ve v7 adapter ile eklenir: `MARKET_CONTEXT_V7.md`.
Unknown tarihsel receipt teşhistir, PIT veya shadow PASS'i değildir.
2026-10-08 bakımında yeni declarative `mechanism` kaydı öncesi train-only
güç/maliyet fizibilitesi zorunludur: `research_feasibility`, kalibrasyon girdisi
ve uygulama hash'leri şablonda/plan girdilerinde kilitlenir. MDE hedeflenen
power, hata bütçesi, tüm hipotez bütçesi ve açık bağımlılık varsayımını içerir;
yetersiz plan claim almadan durur. Bu ek araştırma kapısı veya alpha PASS'i
değildir; eski immutable kayıtlar yeniden yazılmaz. Bakım/validation-only
etiketi yeni mekanizma aramasını saklamak için kullanılamaz. Ekonomi/stop
modelleri ve gerçek tamamlanma sınırı: [EXECUTION_ASSUMPTIONS](EXECUTION_ASSUMPTIONS.md).
Çoklu sembol pozisyonları ve ham alt
programların karma LONG/SHORT sepeti ortak önkayıtlı saat/çıkış ve risk
sözleşmesiyle tek cüzdanda desteklenir. Bileşen önceliği/kimliği/hash'i tam karar
izine bağlanır; sepet yeni adaydır ve eski alt-program PASS'lerini devralmaz.
Aynı sembolde hedge veya farklı bileşen saat/çıkışları bu kapsamda değildir.
Tarihsel gövde ve tarihli eklerdeki eski
aday/gate sonuçları güncel hattın yetenek eksikliği ya da yeni onay değildir.

v1 kayıtları tarihsel ve salt okunurdur: mevcut kayıtlar doğrulanıp incelenebilir,
ancak yeni v1 deney kaydı açılamaz. Yeni deneylerde
`analysis/strategy_factory/templates/research_plan_v2.template.json` ve
`analysis/strategy_factory/templates/research_report_v2.template.json` yetkili
şablonlardır. Aynı dizindeki v1 şablonları yalnız tarihsel kayıt/rapor biçimini
açıklar.

v2 kayıt kimliği, deneme claim/receipt/seal muhasebesi, train-only seçim ve
desteklenen adaylar için ham veri → karar → ortak motor → ledger yürütmesini
kapsar. Yetkili giriş `research_governance execute`, terminal raporlama
`registered_trial_reporting` modülüdür. Kalıcı kayıtlar
`analysis/research_protocol/` altındadır; `analysis/runs/` aşağı akış paketleme
alanıdır. Emekliye ayrılmış üçlünün tarihsel ham yürütme kanıtı
[2026-10-01 indeksinde](../analysis/reports/three_reference_raw_migration_20261001_diag13.md)
ayrılmıştır. Bu yapısal yetenek tamamlanmış bilimsel WF/MC/bağımsız-sinyal veya
shadow kabulü değildir; contract doğrulaması tek başına gözlem izni vermez.

Backtrader referans motoru her işlenen mum için sinyal/sinyal yok/bloke kararını
ve bağlı emirlerin sinyal zamanını artık kaydeder. `decision_trace.py` bu izi
motorun tükettiği girdi hash'ine ve `StrategyIdentity` kimliğine bağlar; zaman
temeli açıkça `bar-close-assumed` kalır. Bu yapısal iz, ham veriden bağımsız
üretici, gözlenen context erişilebilirliği, koruyucu çıkış/sizing/risk ve tam
uçtan uca kanıtın yerine geçmez; eski nominal-close iz tek başına
`canonical_decision_trace` kapısını geçirmez. Yeni genel hat ham receipt/sinyal/
finansal motor izini içerikçe doğrular; gerçek receipt kaydı yoksa point-in-time
PASS yine üretilemez.

### Debug düzeltmesi: eksik kanıt başarı değildir

Ortak backtest artık next-open giriş mumunun SL/TP yolunu da işler. Eski, giriş mumunu atlayan sonuçlar yeni motorla tekrar üretilmeden karşılaştırma kanıtı sayılmaz. Contract/safety onayı varsayılan olarak kapalıdır; çağıran adapter gerçek kontrollerini açıkça vermelidir. Eski adapter'ın bu nedenle durması otomatik izin verilerek giderilmez.

IID/permutation Monte Carlo ve trade-dilim walk-forward çıktıları `NOT_VALIDATED` tanılarıdır. Tam model refit ve synchronous portfolio bootstrap yerine geçirilemezler. Yeni regresyon paketi: `tests/test_pipeline_debug_regressions.py`. Düzeltme kapsamı ve kalan işler: `analysis/reports/pipeline_debug_fix_20260905.md`.

## Neden değişti?

[Backtest denetimi](../analysis/reports/backtest_audit_20260905/README.md) gelecekteki kaybın erken kullanılması, eğitim getirilerinin ekonomik sonuçla karıştırılması, sahte walk-forward, yanlış bootstrap/DD ve holdout üzerinden profil seçimi buldu. Sorun yalnız emir muhasebesi değil, araştırma kanıtının üretimi ve kabulüydü.

**Bir raporun hash'i doğrulanması onun doğru olduğunu kanıtlamaz. Aynı kodun yeniden aynı sonucu vermesi bağımsız doğrulama değildir.**

## Değiştirilmeyecek kimlikler

- `LONG_FROZEN_CORE_69K`
- `LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER`
- `LONG_TRANSITION_BARRIER_PATH_CLASSIFIER`
- `SHORT_70K_SIDEWAYS_FEATURE_GUARD`
- `SHORT_70K_TARGETED_CAUSAL_RANKER`

Bunlar korunmuş araştırma referanslarıdır; beşinin de doğrulanmış veya aktif olduğunu ifade etmez. Kaynak kimliği: `analysis/reports/strategy_surface_20260903.json`. Aday adı, rejim kapsamı, kaynak ledger ve metrik birimi doğrulanmadan kâr tablosu sunulmaz. Eski dosyalar silinmez, başarısız olanın yerine başka aday sessizce geçirilmez.

## Tek yetkili araştırma kaydı ve raporlama akışı

Yeni iki LONG mekanizması için eski v1 lane
`analysis.strategy_factory.mechanism_pipeline` paketidir. Bu v1 runner yeni
önerileri authoritative deney olarak çalıştıramaz: `run` yeni öneride kampanya
bütçesini claim etmeden önce `CAPABILITY_REQUIRED` ile durur. Bu lane yeni
alpha araması değildir. Agent'ın JSON önerisi ve mevcut proposal sözleşmesine
uygunluk kontrolü dışındaki sınırlar, feature birimleri ve tarihsel kanıtın
kapsamı:
[Mekanizma agent devir sözleşmesi](MECHANISM_AGENT_HANDOFF.md).
Bakımcı v2 yeteneğini taşımadan bu lane yeni authoritative koşu üretmez; eski
adayların kabulünü yenilemez ve genel portfolio/live onayı vermez.

```text
Mevcut baseline + denetim bulgusu
  → eksiksiz blueprint + research_plan_v2
  → REGISTER (immutable plan / StrategyIdentity / kaynak hash'leri / trial bütçesi)
  → her koşudan önce bütçeden sayılan durable trial claim / TrialReceipt
  → deneme ve train-only seçim gözlemleri
  → claim kümesini SEAL et
  → bütün claim'ler + ledger + kanıtlarla research_report_v2
  → REPORT CONTRACT kontrolü
  → bilimsel/bağımsız kanıt incelemesi
  → ayrı ve tamamlanmış shadow yetki kapıları; v2 contract PASS tek başına yetmez
```

Ortak kayıt ve doğrulama sınırı `analysis/strategy_factory/research_governance.py`; paketleme sınırı `research_orchestrator.py`. Yeni backtest motoru eklenmedi. Eski lab'lar henüz tek tek adapter'a taşınmış değildir: çıktılarını analiz etmek mümkündür, ancak kayıtlı rapor olmadan yeni shadow bundle üretemezler.

2026-10-01 kaynak ayrımı: ham input/decision adaptörleri `research/execution/`,
ortak saf feature hesapları `research/features/`, LONG kuralı ve SHORT rolling
üreticisi `research/strategies/`, yöntem bazlı gate hesapları
`research/validation/` altındadır. Eski import girişleri aynı modül nesnesine
yönlenir; eski lablar yeni ham yürütmenin bağımlılığı değildir. Merkezi kayıt,
kalıcı `analysis/research_protocol/` store'u ve admission politikası değişmez.
Yeni yetkili koşu yeni kaynak yollarını/hash'lerini önkayıtlamalıdır; eski
registration/claim/seal/raporlar değiştirilmez.

## Koşudan önce zorunlu plan — v2 yeni deney standardı

Yeni deney için `analysis/strategy_factory/templates/research_plan_v2.template.json`
doldurulur. `research_plan.template.json` v1 tarihsel şablondur ve yeni kayıt
için kullanılmaz. Her iki şablon da tek başına çalıştırılabilir/valid deney
değildir.

Plan şunları kilitler:

- Aday ID/version, sorulan tek soru, mekanizma hipotezi ve hipotezi yanlışlayacak sonuç.
- Değişiklik kapsamı: validation / entry / exit / risk / mechanism / data. Bir exit deneyinde sinyal veya coin evreni sessizce değişmez.
- Baseline, eksiksiz blueprint, veri/context/kod/execution/katalog dosyalarının gerçek yolları ve SHA-256'ları. Dirty worktree varsa yalnız git commit yeterli değildir; kullanılan kod dosyaları da hash'lenir.
- Açık başlangıç/bitiş, coinler, rejimler, timeframe. Gün sayısı veya evren agent tarafından büyütülmez.
- Train/evaluation/holdout tarihleri; maksimum label horizon + entry latency kadar purge, ayrıca embargo. Önceden görülen holdout `holdout_previously_seen=true` olur; yeni lockbox diye sunulmaz.
- Maliyet modelleri, execution profile hash'i, parametre hash'i, seed, train-only seçim objective'i ve **deneme bütçesi**.
- `strategy_identity`: `candidate_id`, `candidate_version`, blueprint / execution
  profile / parameter hash'leri ve sabit executable source rolleri
  `signal`, `entry`, `suppression`, `exit`, `sizing`, `risk`. Her rolün SHA-256
  değeri kayıtlı `code` veya `execution` girdilerinden biriyle eşleşir; bu bir
  içerik kimliğidir, decision trace değildir.
- Güncel `tradebotu_strategy_identity_v2`, yürütmede tüketilen kural girdilerini
  `definition_inputs` içinde tür→SHA-256 olarak ayrıca bağlar: LONG sinyal/
  exclusion tarifleri ve SHORT quantile kaynağı. Kayıt ve yürütme bu eşleşmeyi
  zorunlu denetler. Eski identity v1 aynen okunur; bağlanmamış kural girdileriyle
  yeni yetkili koşu başlatamaz. Kural veya kaynak değişimi eski kaydı yeniden
  hash'leme izni değildir; yeni değişmez kimlik/kayıt gerektirir.
- `candidate_family` ve `evaluated_periods`; her dönem `period_id`, `start`,
  `end`, `previously_seen` taşır. Önceden görülmüş dönem untouched holdout
  olarak sunulamaz.
- v2 `selection`: `metric="train_score"`,
  `score_formula="sum_net_bps"`, `direction="max"` veya `"min"`,
  `tie_breaker="lexicographic_trial_id"`. `objective`, direction ile tutarlı
  olarak `maximize_train_score` veya `minimize_train_score` olmalıdır.

```text
python -m analysis.strategy_factory.research_governance register <research_plan_v2.json>
```

Kayıt `analysis/research_protocol/registrations/<experiment_id>/registration.json`
altında oluşturulur. Aynı ID farklı planla tekrar kaydedilemez. Kaynak
değiştiyse yeni ID/version ve gerekçe gerekir. Kayıt, geçmişte yapılmış taramayı
geriye dönük pre-registration yapmaz.

## Denemeden önce claim, rapordan önce seal

Normal akışta `execute` kendi claim'ini ham girdileri okumadan/modeli fit
etmeden önce alır. Aynı trial için önce elle `claim`, sonra `execute` çağırmayın:
önceden kalmış claim kesinti muhasebesidir, yeni yürütme izni değildir.
Tamamlanmış tekrar mevcut sonucu döndürür; kesilmiş deneme bütçede kalır.

```json
{"registration": {"path": "analysis/research_protocol/registrations/<experiment_id>/registration.json", "sha256": "<registration-file-sha256>"}, "trial_id": "trial_001"}
```

```text
python -m analysis.strategy_factory.research_governance execute <execute_request.json>
python -m analysis.strategy_factory.registered_trial_reporting <execute_request.json>
```

Terminal raporlayıcı bütün claim'ler ve önkayıtlı roster tamamlanmadan seal
etmez; koşuyu yeniden çalıştırmaz. `claim`/`seal` CLI'ları düşük seviyeli
muhasebe/entegrasyon araçlarıdır, normal execute akışının ön koşulu değildir.
Claim bütçeyi atomik tüketir ve `TrialReceipt` üretir; hata, iptal ve kesinti
claim olarak kalır. Düşük seviyeli claim isteğindeki `evaluated_periods`,
kayıtlı plandaki dönemlerle birebir aynı olmalıdır. Örnek istek:

```json
{
  "registration": {
    "path": "analysis/research_protocol/registrations/<experiment_id>/registration.json",
    "sha256": "<registration-file-sha256>"
  },
  "trial_id": "trial_001",
  "strategy_identity_hash": "<strategy-identity-sha256>",
  "parameter_hash": "<parameter-sha256>",
  "candidate_family": "<candidate-family>",
  "evaluated_periods": [
    {"period_id": "evaluation_1", "start": "<UTC>", "end": "<UTC>", "previously_seen": true}
  ]
}
```

```text
python -m analysis.strategy_factory.research_governance claim <claim_request.json>
```

CLI çıktısındaki receipt, trial başlamadan kalıcılaştırılmış claim'in kanıtıdır.
Tamamlanmış `PASS`, `FAIL` ve `RESEARCH_MORE` denemeler `train_score` ve hash'lenmiş bounded
train-observation artefaktı taşır. Bu artefakt yalnız kayıtlı train aralığındaki
benzersiz olayları içerir; her olayın `signal_available_at` ve
`outcome_available_at` zamanları bu aralık içinde olmalı, net değeri
`gross_return_bps - fee_bps - slippage_bps + funding_pnl_bps` aritmetiğiyle
eşleşmelidir. Puan, bu satırların `net_bps` toplamıdır. Evaluation/holdout
gözlemi seçim puanına giremez. `ERROR` ve tamamlanmamış `RESEARCH_MORE`
(`finished_at=null`) gerekçe taşır ve train puanı taşımaz. Tamamlanmış native
`RESEARCH_MORE`, yürütmenin bittiğini fakat bilimsel kapıların tamamlanmadığını
belirtir; kalite PASS'i değildir.

Planlanan denemeler tamamlandıktan ve her claim'in sonucu kaydedildikten sonra
claim kümesi seal edilir. Seal yeni claim'leri kapatır; dolayısıyla bütün
denemeler rapora girmeden seal etmeyin. Seal isteği aynı kayıt referansını taşır:

```json
{"registration": {"path": "analysis/research_protocol/registrations/<experiment_id>/registration.json", "sha256": "<registration-file-sha256>"}}
```

```text
python -m analysis.strategy_factory.research_governance seal <seal_request.json>
```

Seal hash'i rapora yazılır. Rapor, sealed receipt kümesindeki her trial'ı tam
bir kez içermelidir; gizli, eklenmiş veya yinelenmiş trial kabul edilmez.

## Araştırma disiplini

1. Önce pipeline/correctness sorunu çözülür, sonra edge ölçülür. Hatalı kazancı korumak hedef değildir.
2. Model yalnız train'de fit edilir; ileri label'lar split sınırını aşamaz. Eğitim içi PnL yalnız `train_diagnostic` olarak kalır.
3. Closed-bar bilgisi, fill zamanı ve outcome availability ayrıdır. Henüz kapanmamış kayıp pause/sizing/filtreyi etkileyemez.
4. Model WF kontrolü train → purge → fit → sonraki zaman aralığında inference → roll/refit olmalıdır. Trade listesini altıya bölmek WF değildir.
5. Aynı ledger'ın VectorBT/Backtrader muhasebe eşleşmesi, sinyalin bağımsız yeniden üretimi değildir. İkisi ayrı kanıt ister.
6. Risk/sizing, alpha ve maliyet senaryoları ayrı boyutlarda ölçülür. 1x bps toplamı, kaldıraçlı trade ROI ve bileşik cüzdan getirisi birbirine çevrilerek pazarlanmaz.
7. Holdout başarısızsa ikinci adaya holdout'a bakarak geçilmez. Hipotez değişirse yeni deney; daha önce incelenen dönem yine incelenmiş sayılır.
8. Aynı fill setindeki maliyet etkisi ile maliyetin pause/entry lifecycle'ını değiştirdiği executable replay ayrı gösterilir.
9. Bütün başarısız/iptal/hatalı denemeler ve parametreler trial listesine girer. Yalnız kazanan raporları saklamak yasaktır.
10. Daha iyi shifted/random sonucu varsa nedenini araştırmak **ayrı önkayıtlı hipotezdir**, geriye kaydırılmış geleceği kullanan sinyal değildir.
11. Gereksiz CSV üretimi yok. JSON kanıt + okunabilir Markdown rapor esastır; ledger mevcut uygun formatında tutulur.

## Zorunlu sonuç raporu

Yeni deneyde `research_report_v2.template.json` doldurulur; eski
`research_report.template.json` ve `.md` v1 tarihsel biçimlerdir. Markdown özeti
JSON ile aynı sonucu açıklamalıdır; çelişki varsa başarı ilan edilmez. Şablonlar
placeholder içerir ve doğrudan valid rapor değildir.

Zorunlu içerik:

- Kayıt referansı, kimlik, başlangıç/bitiş ve environment kanıtı.
- StrategyIdentity hash'i, candidate family, evaluated periods ve sealed
  claim kümesinin hash'i.
- Bütün TrialReceipt'ler ve her claim'in sonucu; seçilen trial yalnız kayıtlı
  train-only score'a göre belirlenir. Eşit puanda lexicographic trial ID
  kullanılır. `PASS`/`FAIL` sonucu ve seçilen trial kalite ya da kabul kararı
  değildir.
- Baseline karşılaştırması ve aynı-eşleşmiş işlem katkıları.
- Ledger ve evidence yolları + hash'leri. Filename/substring eşleştirmesi yok.
- Train diagnostic / evaluation / holdout / recent 120d ayrı metrikler; net, kazanç, kayıp, trade sayısı, DD ve birimler. PF, maliyet, coin ve rejim katkıları insan raporunda da açıkça yer alır.
- v2 `minimum_closed_trades` ve `full_pf` penceresi eğitim hariç bütün
  `evaluation` aralığıdır. Eğitim dahil full-scope toplamı yalnız teşhistir;
  v1 tarihsel pencere sözleşmesi yeniden yazılmaz. Native v1 trade ledger'ında
  `signal_time` mum açılışıdır; rapor ve kapı aynı kayıtlı timeframe'den
  hesaplanan nominal kapanışı kullanır. Bu dönüşüm gerçek tarihsel veri
  erişilebilirliğini kanıtlamaz. Raporlama düzeltmesi `evaluation_close_clock_v2`
  sürümünde ayrı yayın yolu kullanır; önceki JSON/kanıtlar değiştirilmez ve
  eski contract sonucu yeni validator onayı diye sunulmaz.
- Sabit report check matrisi: `causality`, `data_coverage`,
  `ledger_arithmetic`, `minimum_closed_trades`, `full_pf`, `recent_positive`,
  `holdout_positive`, `stress_positive`, `max_drawdown`, `walk_forward`,
  `monte_carlo`, `timing_controls`, `cost_stress`, `independent_signal`,
  `portfolio_risk`, `random_p90_beaten`. Bu alanların bulunması veya
  `NOT_VALIDATED` dışındaki bir status beyanı yöntemin v2'de tamamlandığını
  göstermez; `PASS` için doğru yöntem ve bağlı evidence gerekir.
- Her PASS, aynı aday/version/registration'a bağlı doğru yöntemde evidence dosyasına dayanır. Bilinmeyen kontrol yok, missing = PASS yok. `accepted`, `research_only`, `live_promotion` gibi metadata kalite kapısı değildir.
- Monte Carlo `PASS`, yalnız yeniden üretilebilir bir bootstrap hesabı demek değildir: terminal p05 pozitif ve p95 drawdown kayıtlı `execution.monte_carlo_max_drawdown_p95_bps` limitinin içinde olmalıdır. Limit plan kaydında önceden bulunmalıdır; ölçüm geçerli ama eşik başarısızsa `FAIL`, eşik yoksa `NOT_VALIDATED` kalır.
- Monte Carlo sermayesi de önkayıtlı olmalıdır: `execution.portfolio_initial_equity_usd` pozitif/finite olmalı ve MTM başlangıç equity'siyle aynı olmalıdır. MTM her zaman kayıtlı zaman damgalı funding olay artifact'ı ister; net funding sıfır olsa bile ara nakit akışları korunur.
- Forward `PASS` için fold OOS net getirisi kayıtlı eşikle karşılaştırılır ve
  pozisyon/emir/cüzdan yaşam döngüsü dilimlerde sıfırlanmaz. Eğitilen model için
  gerçek purged rolling refit gerekir. Sabit kural için takvim bazlı continuous
  forward kullanılır; sıfır model fit'i açıkça yazılır, model WF diye etiketlenmez.
- Timing kontrolünde gecikmiş/random senaryoların fill, exit ve getirisi ham candle fiyatlarından yeniden yürütülmelidir; yalnızca saat kaydırmak ve senaryo PnL'si beyan etmek yeterli değildir. Ayrı sinyal implementasyonu da kayıtlı ham barlarda gerçekten çalıştırılıp tam karar maskesi kıyaslanana kadar `independent_signal=PASS` kabul edilmez.
- Random-control `PASS` için seeded event-return örneklemesi yeterli değildir:
  null sinyaller kayıtlı ham barlardan üretilip aynı ortak cüzdanın model
  fill/exit/funding yaşam döngüsünde yürütülmelidir. Helper'ın veya sentetik
  testin geçmesi seçilmiş gerçek adayın koşularının tamamlandığını göstermez.
- Random-control `PASS` için yalnız `first_signal_wins_non_overlapping` metadata'sı yetmez: kayıtlı ledger ve her seeded null-run örneğinin gerçek entry/exit aralıkları aynı sembolde yeniden kontrol edilir. Olay-havuzu örneklemesi tek başına raw candle random-signal üretimi veya independent-signal kanıtı değildir; bu iddialar `NOT_VALIDATED` kalır.
- Genel `portfolio_risk` kanıtı sized fill'lerden ortak nakit, toplam teminat,
  exposure, açık stop riski, nakit-zamanlı funding ve toplam tarihli maintenance/
  cross-wallet tasfiyeyi yeniden hesaplar. Eksik book/receipt/funding/filter/tier
  gerçeği varsa `NOT_VALIDATED`; yarım yaşam döngüsü `NON_COMPARABLE`, limit
  ihlali `FAIL` kalır. Modelde PASS gerçek borsa fill garantisi değildir.
- Olumsuz sonuçlar, eksik kanıtlar, veri sınırlamaları ve bir sonraki tek adım.

```text
python -m analysis.strategy_factory.research_governance validate <research_report.json>
```

`research_report_v2` için `REPORT_CONTRACT_PASS`: raporun yapısı, v2 kimliği,
sealed claim/receipt kümesi, trial sonuçları ve kanıt bağları geçerlidir.
**Kârlılık onayı değildir.** Her-mum ham yürütme izi ayrıca doğrulanır;
tamamlanmış WF/MC/independent-signal kanıtı contract PASS'ten çıkarılamaz. Eksik/başarısız
kontrol `RESEARCH_MORE`; tüm evidence mevcut olsa da `EVIDENCE_REVIEW_REQUIRED`.
Bu sınır tek başına shadow gözlem izni veya live terfisi üretmez.

v1 raporlarda trial listesi üretici tarafından beyan edilir. v2 raporunda da
listeyi üretici kurar, ancak validator'ın listeyi sealed claim kümesiyle birebir
eşleştirmesi gerekir. Bu provenance/accounting kontrolüdür; trial çalıştıran
merkezi legacy runner değildir. Protokol kayıt dışı Python çalıştırmayı işletim
sistemi düzeyinde engellediğini iddia etmez. Agent kuralları ve paketleme sınırı
kayıt dışı sonucu yetkili aday haline getirmeyi engeller. Merkezi v2 trial runner
yalnız sabit desteklenen adapter'ları çalıştırır; desteklenmeyen mekanizma
`CAPABILITY_REQUIRED` kalır. Ledger-arithmetic PASS beyanında otomatik fiyat/maliyet/pencere-
metrik mutabakatı artık zorunludur: [kanıt sözleşmesi](VALIDATION_EVIDENCE_CONTRACT.md).

## Paketleme ve araştırma kalitesi ayrımı

`build_research_run(..., protocol_report_path=...)` kayıt, kimlik, blueprint,
parametre/profile hash'i ve ledger bağını denetler. Yeni bundle için kayıtlı
raporun yanında causality, data coverage ve ledger arithmetic evidence'ı
zorunludur. Ekonomik/WF/MC, random control, timing veya portfolio-risk kanıtı
başarısız/eksikse bundle yalnızca `SHADOW_PAUSED` denetim artefaktı olarak
üretilebilir; shadow gözlem izni verilmez. v2 registration/report/TrialReceipt
contract'ı bu araştırma ve admission migration'larını tamamlamaz. Gözlem için
contract+safety ile birlikte bütün zorunlu research gate'leri açıkça `PASS`
olmalıdır. Live her zaman ayrı yetkilendirme gerektirir.

Eski raporlar inceleme/legacy manifest olarak tutulabilir. Protokolsüz yeni shadow paketleme reddedilir; sessiz otomatik migration veya eski sonuçları yeniden “doğrulanmış” diye freeze etmek yoktur.

## Agent teslim kontrolü

Her teslimde tek bir özet:

1. Hangi aday/version, hangi deney ve hangi tarih/coin/rejim kapsamı?
2. Baseline'a göre tam olarak ne değişti, ne sabit kaldı?
3. Hangi testler gerçekten çalıştı, hangileri eksik/başarısız?
4. Net ekonomik sonuç hangi birimde ve hangi dönemde?
5. Sonuç: hata düzeltildi / hipotez reddedildi / araştırma sürüyor / ayrı gözlem incelemesi. “Hepsi tamam” ancak gerçek kapsamdaki tüm işleri bitirince.

## Tarihsel migration kaydı (2026-10-01)

Bu aşamadaki doğrulama `scripts/run_test_matrix.ps1` içindeki `smoke`,
`research`, `runtime`, `mechanism` ve `governance` paketleriyle tekrarlanır.
Geçen test sayısı tüm legacy lab'ların, kanonik strateji yürütmesinin veya
canlı sistemin doğrulandığı anlamına gelmez.

1. Bu protokol + v2 kayıt/rapor/receipt contract'ı; migration kapsamı yapısal ve kademelidir.
2. Beş mevcut aday için v2 **validation-only** önkayıtlar ve ortak adapter'lar; yeni alpha araması değil. Yeni v1 kayıt açılmaz.
3. Rolling refit ve ayrı sinyal implementasyonu adapter'ları vardır; aday bazında yaşam döngüsünü tamamlayan ekonomi/bağımsızlık kanıtı ve gerçek point-in-time veri denetimi ayrıca gereklidir. Yapısal helper testi bu kanıt değildir.
4. O gün eksik olan synchronous MTM/funding/liquidation/portfolio bootstrap
   genel v5 olay motoru ve ortak cüzdanında uygulanmıştır; gerçek adayın veri
   kanıtı ve tamamlanmış koşusu ayrıca gerekir. Eski sealed sonuç değişmez.
5. Yeni sonuçlara dayalı bağımsız kanıt incelemesi; ancak tüm zorunlu gate'ler geçtikten sonra observation bundle değerlendirilebilir.

### Kesintisiz forward doğrulaması — 2026-10-01

Yeni planlar `execution.walk_forward_lifecycle=continuous_shared_engine_v1`
ve önkayıtlı `walk_forward_min_net_bps` ile tam schedule/source pin'lerini
taşır. SHORT yöntemi gerçek purged rolling refit; sabit-kural LONG yöntemi
`fixed_rule_forward_raw_execution_v1` olup model fit'i değildir. Bir motor
dilimlerdeki pozisyonları/cooldown/pause'u taşır; gaps/runoff'ta entry kapalıdır.
Eksik runoff veya açık lifecycle PASS olamaz. Eski sealed üçlü ve flat-fold
kanıtları değiştirilmez; yeni yetkili koşu güncel source hash'leriyle yeni
preregistration gerektirir.

Terminal rapor sonrası `python -m
analysis.strategy_factory.registered_trial_reporting --forward <request.json>`
kullanılır; request `source_report={path,sha256}` referansını içerir. Seçilmiş
train-only trial yeniden bağlanır, ham yürütme ve hesap doğrulanır, ayrı
successor rapor yayınlanır. Parent rapor ve başka gate'lerin durumu değişmez.
Bu işlem yeni alpha araması, kampanya reseal'i veya shadow/live izni değildir.

### Bağımsız LONG ve tek-kapı rapor zinciri — 2026-10-01

`registered_trial_reporting --independent <request.json>` kayıtlı seçilmiş
LONG'un ayrı raw feature/sinyal hesabını gerçek ortak motora verir. Bütün mum
maskesi, context blokları, emir/event/unfinished lifecycle, engine input hash'i
ve ledger karşılaştırılır. Üretim feature/kural fonksiyonları veya hazır trade
zamanları referans üreticisinin girdisi değildir. Tarihsel gözlenen erişim
zamanı eksikse NOT_VALIDATED kalır; eski LONG raporu yeni aday kanıtı değildir.

Yeni kapı çıktıları (WF, independent, Monte Carlo ve diğer zorunlu kapılar)
`single_gate_evidence_successor_v1` biçiminde
immutable parent rapora bağlanır. Yalnız belirtilen kapı ve okunabilir özeti
değişebilir. Önceki parent ve bütün diğer kanıtlar tekrar doğrulanır; kapılar
bir zincirde birikebilir. Eski forward/root-only successor biçimleri yalnız
uyumluluk için okunmaya devam eder. Tek kapının PASS'i shadow/live izni değildir.

Raw-control kanıt referansı aynı parent/delta sınırındaki
`single_artifact_evidence_successor_v1` ile `artifacts.selected_raw_control_successor`
altına eklenir; bilimsel kapı durumlarını değiştirmez. Sonraki kapı güncellemeleri
bu kanıtı korur. Eski root-marker kanıtı yeni child'da taşınır, parent yeniden
yazılmaz. Rapor güncelleme sırası bilimsel sonuçları veya kanıtın korunmasını
değiştiremez. Detay: `docs/ARCHITECTURE_REPAIR_20261001.md`.

### Aday-adından bağımsız kural yürütmesi — 2026-10-03

Yeni sabit-kural mekanizmaları `tradebotu_rule_program_v1` ile ifade edilebilir;
`declarative_shared_engine_v1` dispatch'i aday adıyla denklem seçmez. Ayrıntılı
sözleşme ve gerçek tamamlanma sınırları `docs/DECLARATIVE_PIPELINE.md` içindedir.
Tam blueprint, immutable program/profile/source pin'leri, v2 trial roster ve
koşu öncesi claim hâlâ zorunludur. Eski katalog/rapor kimlikleri eşlenmez.

Gözlenen receipt saatleri yeni, ayrı `observed_receipt_next_open_v1` sözleşmesini
kullanır; geç veri geçmiş açılıştan fill alamaz. Eski nominal-close kanıtları
yeni saate sessizce yükseltilmez. Funding/mark/stop/ortak cüzdan yürütmesi vardır;
bu, intrabar fill/depth/liquidation gerçeklerinin bulunduğu anlamına gelmez.

Yeni generic random/timing/stress/ham-blok MC hesapları kayıtlı ve kesinti-hesaplı
kontrol artefaktlarıdır. Nakit-increment bootstrap ile aynı yöntem değildir;
ham fiyatlarda sinyal yeniden hesaplanır ve blok birleşiminde motor resetlenmez.
Sabit-kural forward'a model refit/WF denmez. Rapor bilimsel kabul durumunu sayısal
karşılaştırmadan ayırır; eksik yöntem/veri kanıtı için otomatik PASS yoktur.
Generic finansal kabul/runtime bağlantıları v5'te vardır; bunların bulunması
yeni bir mekanizmanın shadow'a hazırlanmış olduğu anlamına gelmez. Mevcut 16
zorunlu kapı ve gerçek aday/veri kanıtı gerekliliği değişmedi.

### Genel kapı kanıtı ve koşullu finansal iz — 2026-10-04

`research_governance rule-gates` aynı immutable rapor zincirine bütün genel
ölçümleri bağlar. `gate_evidence_batch_successor_v1` yalnız sıralı/benzersiz ilan
edilen kapıları ve insan özetini değiştirir; kimlik, seçim, canonical metrikler,
önceki rapor ve ilgisiz kanıtlar korunur. Validator ham yürütmeyi, kontrol
claim/outcome'larını ve hesap içeriğini tekrar doğrular. Sabit kuralların forward
kapısı kayıtlı takvim dilimlerini kullanır; sıfır fit/refit açıkça yazılır.

Yeni koşularda `registered_rule_execution_profile_v2` ve tam işletim parametreleri koşudan
önce kilitlenir; araştırma/paketleme arasında profile/parametre hash'i çevrilmez.
Giriş gecikmesi ve receipt nedeniyle kaçırılan açılış, maksimum label/purge ve
kontrol runoff'una dahildir. Legacy finansal/paper sözleşmesi sessizce kullanılmaz.

SQLite mum gözlemleri ve `RuleEconomicObserver` restart sonrası gerçek alınma
saatini/ham snapshot'ı ve tekil funded işlem yayınını korur. Tüketilmiş veri
düzeltmesi veya geçmiş settlement eklenmesi eski kararları değiştirmek yerine
kanıtı durdurur. EMA tam anchored geçmiş olmadan sinyal üretemez. Saatlik koşullu
replay, gerçek quote/fill/partial-fill/liquidation kanıtı değildir. Bu yürütme
yeteneklerindeki açıklar ve eksik piyasa gerçekleri ayrı raporlanır; bütün
zorunlu kapılar PASS olmadan shadow gözlem/aktivasyon hâlâ yasaktır.

Saat sütunu tek başına observation kanıtı değildir. Generic raw girdisinin
`receipt_artifact` referansı aynı sembolün `observed_closed_candle_receipts`
girdisi olmalıdır; validator collector SQLite snapshot'ının revision zincirini,
ham mum hash'lerini ve kapanış-sonrası saatleri kontrol eder. Aktif yazılan DB
yerine yeni/üzerine yazılmayan committed snapshot kaydedilir. Gerçek kaydı
olmayan tarihsel saatler varsayılarak PASS üretilemez.

Son işlemleri sentetik fiyattan kapatmak yasaktır. Tam yaşam döngüsü ölçümü için
isteğe bağlı `execution.study_window` denemeden önce kilitlenebilir:
`schema_version=closed_lifecycle_study_v1`, `signal_end=<UTC>`. Tam horizon,
gecikme ve son execution mumu için runoff bırakılır; sonraki ham sinyaller
izden silinmeden research-window tarafından bloke edilir. Runtime strateji
kuralı/stopu değişmez; cutoff yoksa yarım yaşam döngüsü NON_COMPARABLE kalır.

Paketleme CLI'si registered generic release profilini tam olarak kullanır;
diagnostic profili legacy varsayılana çevirmez. Generic scope varsayılanı
`registered` olup ayrıca `--scope` belirtilebilir. Explicit timeframe/horizon
kilitli profile aykırıysa paketleme durur. V2 raporda aday adının eski
`MECH_LONG_` öneki olması legacy mekanizma runner'ına yönlendirmez.

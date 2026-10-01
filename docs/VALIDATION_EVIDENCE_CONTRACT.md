# Hesaplanan doğrulama kanıtları

Bu modüller yeni sinyal üretmez, live çalıştırmaz, eski raporlara geriye dönük onay vermez. Strateji üzerinde kullanım öncesinde RESEARCH_PROTOCOL plan kaydı zorunludur. Sentetik correctness testleri strateji araştırması değildir.

## 1. Ledger → rapor mutabakatı

`analysis.strategy_factory.ledger_reconciliation.reconcile_ledger(path, plan, metrics, dimensions)` JSON `trades` listesi veya parquet okur. Governance `ledger_arithmetic=PASS` beyan edildiğinde bunu otomatik çalıştırır; evidence dosyasındaki PASS yazısına güvenerek atlamaz.

Rapor `ledger_dimensions` alanında tam `scenario_id` ve `engine` bildirir. Her ledger satırı:

- Kimlik: `trade_id`, `candidate_id`, `candidate_version`, `symbol`, `regime`, `timeframe`, `scenario_id`, `engine`, `side`.
- Saatler: timezone-aware `signal_available_at`, `entry_time`, `outcome_available_at`.
- Muhasebe: `entry_price`, `exit_price`, `gross_return_bps`, `net_return_bps`, `fee_bps`, `slippage_bps`, `funding_pnl_bps`.

**Fiyat sözleşmesi:** entry/exit referans fiyatları slippage öncesidir. Slippage zaten fill fiyatına yedirilmişse adapter ayrıca tekrar düşmemelidir. Bu sözleşmeye sessiz tahmin/alias dönüşümü yoktur. Fee ve slippage iki bacağın toplam, pozitif maliyetidir; funding işaretli PnL'dir. Tüm bps değerleri giriş notional'ı bazındadır. Farklı schema açık adapter ister.

Pencereler sinyalin kullanılabilir olduğu saate göre:

- train: `[scope.start, train_end)`; outcome train_end'i aşamaz.
- evaluation: `[evaluation_start, scope.end)`; holdout'u içerir.
- holdout: `[holdout_start, scope.end)`.
- recent120: evaluation ile `[scope.end−120 gün, scope.end)` kesişimi.

Evaluation/holdout/recent birbirine eklenmez. Purge aralığındaki trade reddedilir. Tüm outcome'lar scope.end'e kadar bilinmiş olmalıdır. Kazanan/kaybeden toplamları net trade PnL'nin pozitif/negatif parçalarıdır (legacy alan isimleri gross_winner/gross_loser). DD başlangıç sıfırından, aynı anda kapananlar birlikte işlenerek hesaplanır. Bu bps DD, cüzdan MTM DD değildir.

V2 temel ekonomik kapılarında `minimum_closed_trades` ve `full_pf` bu
evaluation penceresini kullanır; eğitim kârı/sayısı onları yeşile çeviremez.
Native LONG/SHORT `registered_*_trade_ledger_v1` sinyal saatini mum açılışı
olarak taşıdığından nominal kapanış kayıtlı timeframe'den türetilir; hem
raporlayıcı hem evidence validator aynı cohort saatini kullanır. Generic
ledger'a tahmini bir saat kaydırması uygulanmaz; açık `signal_available_at`
iki kere kaydırılmaz. Nominal kapanış point-in-time receipt kanıtı değildir.
`evaluation_close_clock_v2` raporlama düzeltmesi eski immutable yayınları
yeniden yazmaz. Eski stored contract PASS yeni hesap sözleşmesine devredilmez.

## 2. Gerçek purged rolling refit

`temporal_validation.rolling_refit(features, targets, outcome_available_at, folds, model_factory, ...)` her fold'da fresh `model.fit` ve ayrı `predict` çalıştırır.

- Feature index, bilgi kullanılabilirlik zamanıdır; düzenli UTC/aware 1h veya 5m grid gerekir.
- Preprocessing (scaler dahil) factory'nin döndürdüğü model pipeline'ının içinde fit edilir.
- Train seçiminde hem purge mesafesi hem gerçek outcome availability/embargo koşulu uygulanır.
- Holdout'a taşan, örtüşen veya boş fold reddedilir. Factory aynı model nesnesini tekrar veremez.
- Train feature/target ve prediction hash'leri, her fold'un gerçek veri sınırları kaydedilir.

Çıktı `contract_status=PASS`, **`status=NOT_VALIDATED`**: gerçek refit çalışmıştır ama kârlılık henüz ölçülmemiştir. Predictions ilgili stratejinin execution adapter'ında ledger'a çevrilip fold ekonomi sonuçları ayrı hesaplanmalıdır. Sadece model eğitildi diye WF ekonomik kapısı geçmez.

Yeni v2 planlar `walk_forward_schedule` içinde fold kimliklerini, sembolleri ve yarı açık `[start, end)` train/test sınırlarını tek tek kaydeder. `purge_bars`, `embargo_bars`, label horizon ve timeframe split/execution/scope ile eşleşmeli; `schedule_sha256` bu sıralı içeriğin kanonik hash'idir. Governance fold sınırlarını ve hash'i rapor kanıtıyla karşılaştırır.

Plan sözleşmesi tek başına yürütme yeteneği değildir. Generic `rolling_refit`
yardımcısının model/prediction çıktısı ekonomik WF kabulüne dönüşmez.
`execution.walk_forward_lifecycle=continuous_shared_engine_v1` yeni önkayıtta
açıkça seçilir. SHORT'un `purged_rolling_raw_execution_v1` yöntemi gerçek
fresh-fit/calibration/inference sınırlarıyla eşleşir. Sabit-kural LONG için
ayrı `fixed_rule_forward_raw_execution_v1` yöntemi vardır: model eğitimi
iddia etmez, `refit_folds=0` taşır. Eski LONG model-refit talebi hâlâ
`CAPABILITY_REQUIRED`; eski flat-fold replay yeni bilimsel PASS değildir.

Bütün sembol/dilimler tek shared engine'de ilk OOS mumunda flat başlayarak
çalışır. Açık/pending pozisyon, cooldown, extension ve semboller arası loss
pause sınırlar boyunca korunur. Dilim boşluklarında ve son testten sonraki
runoff kuyruğunda yeni setup kapalıdır; mevcut işlem çıkışları işlenir.
İşlem signal-bar-open dilimine yalnız bir kez yazılır; çıkış başka dilimde
veya runoff'ta olabilir. Kapanışı görmek için gereken gecikme + en uzun
horizon + broker-notification kuyruğu hem scope hem holdout sınırından önce
tam olmalıdır. Kuyruk eksik/açık işlem varsa `lifecycle_status=NON_COMPARABLE`;
zorunlu kapanış, sıfır PnL veya WF PASS üretilmez.

Forward modülü ve temporal parser ayrıca kayıtlı code input'larıdır.
Tam parent execution/decision trace/ledger hash'lenir; fold artifact'ları
bunun birebir görünümleridir. Validator tam mum kapsamını, setup maskesini,
trade ownership ve yaşam döngüsünü kontrol eder; governance kayıtlı ham
girdilerden tüm yürütmeyi yeniden hesaplayıp persisted kanıtla karşılaştırır.
Registered kod bağımlılıkları geçici kaynak ağacında yeni Python sürecinde
çalıştırılır; parent'taki eski import/cache motoru veya sinyal üreticisi
kanıta karışmaz. LONG yolu kullanılmayan SHORT/model kaynaklarını yüklemez.
`registered_trial_reporting --forward <request.json>` (`source_report` hash
referansı) ayrı immutable successor rapor yayınlar. Parent rapor ve diğer
gate'ler değişemez. Gerçek getiri eşik altındaysa kanıtlı FAIL raporlanır;
bu tek gate'in PASS'i funding/PIT/portfolio veya shadow onayı değildir.

## 3. Eşzamanlı MTM portföy risk denetimi

`portfolio_mtm.replay_sized_fills` önceden açıkça boyutlandırılmış fill ledger'ını ortak mark grid'inde yeniden muhasebeleştirir. MAE'leri toplamaz; her açık pozisyonu aynı saatte mevcut fiyatla değerlendirir. Giriş/çıkış ücretleri ve funding gerçek olay zamanında cüzdana geçer. Funding → mark → exit → yeni entry sırası sabittir.

Her fill: `trade_id`, `candidate_id`, `symbol`, `side`, `entry_time`, `exit_time`, `entry_price`, `exit_price`, `quantity`, `leverage`, `stop_price`, `entry_fee_usd`, `exit_fee_usd`, `close_cost_reserve_usd`.

Girdiler ayrıca `marks` (symbol sütunları), işaretli USD funding event'leri, beklenen funding settlement event listesi ve açık maintenance-rate modelidir. Eksik/tekrarlı funding veya eksik mark grid reddedilir. Fills bu grid üzerinde tam ve sıralı timestamp ister; aynı mum içindeki zamanı tahmin etmez.

Yeni miktar mevcut equity/margin/coin/yön/global risk limitine sığmıyorsa reddedilir. Açık risk/DD/maintenance ihlali sonraki girişleri durdurur; negatif cüzdan sıfıra kırpılmaz. Bu **cross-margin model denetimidir**; gerçek borsa tier, liquidation fee veya fill/stop simülasyonu kanıtı değildir. Standart constant rate yerine gerçek tier modeli entegrasyonu ayrıca gerekir.

Bu fonksiyon eski ekonomik lab'ın MAE tabanlı Pareto taramasını sessizce değiştirmez. O taramanın sonuçları provisional kalır. Gerçek strateji kabulünde yeni sized-fill adapter ve kayıtlı mark/funding girdisiyle çalıştırılmalıdır.

## 4. Ortak path block-bootstrap

`portfolio_mtm.bootstrap_mtm_path` joint MTM equity path'ini 7 günlük calendar bloklarıyla örnekler. Blok içindeki bütün mark aşamaları/DD korunur; günlük kapanışa indirgenmez. Seed deterministik, varsayılan 10.000 koşudur. İki bloktan kısa kapsam doğrulanmış sayılmaz.

Bu, sabit uygulanmış politikanın koşullu path-bootstrap'ıdır. Blok birleşiminde strateji/refit/miktar yeniden hesaplayan policy-resimulation değildir; likidite ve kapasite kanıtı olarak kullanılamaz. Terminal p05 pozitif ve DD p95 limit içinde olmalıdır.

## 5. PASS kanıtının kayıtlı plana bağlanması

PASS metadata'sı tek başına kanıt değildir. Kayıtlı plan bağlamında:

- `data_coverage` evidence'ı üst seviye scope'u (tarih, semboller, timeframe) planla aynı taşımalı ve planın bütün `data`/`context` input'larını path + SHA-256 + role ile tam bir kez listelemelidir. Her input'un gerçek timestamp kapsamı ve beklenen grid'i ayrıca doğrulanır.
- `monte_carlo` source returns, kapanmış işlem netlerinden oluşamaz. Ayrı ve identity-bound bir `mark_to_market_timeline` artifact'ından türetilmiş bar-level `mtm_return_bps` satırları olmalı; kaynak ledger, MTM timeline ve simulation artifact'ı birbirinden ayrı ve kayıtlı ledger'a bağlı olmalıdır. Seed, source window, cadence ve path horizon kayıtlı execution profiliyle uyuşmalıdır.
- MC drawdown birimlerini sabitlemek için `execution.portfolio_initial_equity_usd` deney planında pozitif ve finite olarak önceden kaydedilmelidir; MTM artifact başlangıç öz sermayesi bununla aynı olmalıdır. Her sized-fill MTM ayrıca kayıtlı timestamped funding artifact'ını taşımalıdır (fonlama olayı olmayan deneyde açık, hash'li boş liste). Net funding PnL'nin sıfır olması ara debit/credit olaylarını atlama gerekçesi değildir.
- Ekonomik Monte Carlo kabulü için p05 terminal getiri pozitif olmalı ve p95 drawdown, deneyden önce planın `execution.monte_carlo_max_drawdown_p95_bps` alanına yazılan limiti aşmamalıdır. Bu limit yoksa sonuç `PASS` olamaz; ölçüm geçerliyse ama kriterlerden biri sağlanmıyorsa sonuç `FAIL` olur. Bu ayrı eşik, hesaplamanın yeniden üretilebilirliğinden bağımsızdır.
- `walk_forward` OOS trade sonuçları fold bazında artifact'lardan yeniden toplanır; toplam net OOS getiri, kayıt öncesi belirlenen `execution.walk_forward_min_net_bps` eşiğini aşmalıdır. Eşik yoksa `PASS` olamaz. Evidence schedule hash'i ve fold sınırlarıyla eşleşmeli, ham model/sinyal/execution hesabı ve eksiksiz yaşam döngüsü doğrulanmalıdır. Bir replay helper'ı veya partial closed ledger bu şartların yerine geçmez.
- `random_p90_beaten` lifecycle etiketi yeterli değildir: kayıtlı gerçek ledger ile seçilen her null-run olayının sembol/entry/exit aralıkları doğrulanır ve aynı sembolde çakışan pozisyonlar reddedilir. Bu, örneklenen olay havuzunun lifecycle tutarlılığını doğrular; tek başına raw candle'lardan random sinyal üretimini veya bağımsız strateji sinyalini kanıtlamaz.
- `timing_controls` yalnızca sinyal maskesini değil, execution ve outcome availability zamanlarını da kayıtlı pencere içinde ve kronolojik olarak kanıtlamalıdır. Mevcut generic validator gecikmeli/random girişleri ham candle fiyatlarından yeniden yürütmediği için timestamp dönüşümü ve beyan edilmiş PnL `PASS` için yeterli değildir; bu replay bağlanana kadar gate `NOT_VALIDATED` kalır.
- `independent_signal` için hash'lenmiş implementation source ve event/mask artifacts, o kodun kayıtlı ham barlarda çalıştırıldığını kanıtlamaz. Validator ayrı implementation'ı bizzat çalıştırıp tüm sinyal maskesini karşılaştırana kadar bu gate `PASS` alamaz ve `NOT_VALIDATED` kalır.
- Event-return örnekleme yolu ham barlardan rastgele sinyal/fill/PnL üretmez.
  `registered_control_replay` ham lifecycle yürütme yoludur; ancak exact trial
  için önkayıtlı tüm null/latency koşuları tamamlanmadan ve içerikleri
  doğrulanmadan random/timing PASS verilemez. Güncel üçlüde bunlar tamamlanmadı.
- `portfolio_risk` MTM artifact'ı kayıtlı ledger'a, plan scope'una ve eksiksiz timeframe grid'ine bağlı olmalıdır. Dosyada yalnızca aynı aday kimliğinin bulunması veya beyan edilmiş coverage sayıları yeterli değildir.
- Mevcut doğrulayıcı ledger PnL'si ve MTM equity'yi uzlaştırsa da exposure, açık stop riski, margin ve maintenance/liquidation ölçülerini kayıtlı fill'lerden yeniden hesaplayıp önkayıtlı limitlere bağlamıyor. Bu nedenle `portfolio_risk=PASS` şu anda reddedilir; bu ölçümleri yeniden yürüten doğrulama eklenene kadar durum `NOT_VALIDATED` kalmalıdır.

Bu bağlam kontrolleri report contract'ını güçlendirir; yine de `REPORT_CONTRACT_PASS` bilimsel kalite, alpha doğruluğu veya shadow/live onayı anlamına gelmez.

## Kabul sınırı

Üç aracın sentetik testlerden geçmesi, beş stratejinin ekonomik kapıları geçtiği anlamına gelmez. Bağımsız sinyal implementasyonu, gerçek aday adapter'ları, untouched değerlendirme ve gerçek exchange risk modeli ayrı kanıtlardır. Bunlar eksikken mevcut NOT_VALIDATED alanları PASS'e çevrilmez.

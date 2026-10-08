# Yeni araştırma hattı — kapsamlı yapısal kapanış

Tarih: 2026-10-02. İnceleme doğrudan bu sohbet içinde yapıldı; yeni sohbet,
alt agent, strateji araması, risk seçimi veya sunucu aktivasyonu yapılmadı.

## Kapsam

Kapsam yalnız son diff veya rapor bağlantıları değil, yeni hattın aşağıdaki
kayıt, hesap, yürütme ve tüketim sınırlarının birlikte çalışmasıdır.

| Alan | Kod sınırı | Kontrol / regresyon kanıtı |
| --- | --- | --- |
| Veri ve zaman | `data/historical_schema.py`, `historical_loader.py`, `candle_clock.py`, snapshot üretimi; `research/execution/registered_inputs.py`, `long_inputs.py`, `short_inputs.py`; `research/features/` | UTC-naive açık adaptör; geç/eksik/sırasız/değişmiş veri; exact-reference captured bytes; OHLC envelope; warm-up, funding cadence, OI freshness; `test_data_canonicalization_regressions`, `test_historical_snapshot_versioning`, `test_point_in_time_candle_clock`, `test_registered_*input*` |
| Kimlik ve kaynak sahipliği | `analysis/pipeline_contracts.py`, `research/strategies/identities.py`, `long_core.py`, `short_features.py`, `short_ranker.py`, compatibility alias'ları | Bütün kaynak/rule hash'leri, definition-input'lar, tek modül kimliği; saf builder'larda I/O/search yok; `test_strategy_identity_contracts`, `test_research_layout_boundaries`, `test_research_architecture_regressions` |
| Öneri / mekanizma sınırı | discovery contracts/controller, mechanism pipeline, blueprint/workbench kabul sınırları | Yeniden adlandırma/list-order aynı mekanizma; gerçek rewiring ayrı; bütçe/persisted accounting; desteklenmeyen graph hesap kapasitesi typed rejection; `test_discovery_*`, `test_mechanism_pipeline`, `test_strategy_blueprint` |
| Önkayıt / deneme / seçim | `research_governance`, `trial_receipts`, `registered_trial_runner` | Atomic create-only registration; kesinti ve concurrency; claim-before-run; başarısız denemeler bütçede; train-only score gerçek native ledger'dan; winner/tie/roster; `test_trial_*`, `test_registered_trial_runner`, `test_research_governance_v2` |
| Ham veri → yürütme → defter | registered LONG/SHORT execution, decision trace, shared Backtrader engine, control-frame serializer | Her mum setup/no-signal/block/suppression; pending, pozisyon, order/event/unfinished state; raw SHORT purged refit; fresh-process/captured sources; `test_registered_candidate_raw_trial_e2e`, `test_registered_short_raw_to_ledger_e2e`, `test_registered_*execution`, `test_decision_trace`, `test_backtrader_reference_strategy` |
| Bilimsel kapılar | `research/validation/{correctness,causality,independent_signal,long_independent_signal,walk_forward,controls,costs,economics,monte_carlo,portfolio}.py`, registered WF/control/MC/portfolio producers | Metadata-only kanıt, same-implementation bağımsızlık, supplied-prefix maskeleri, farklı sürüm/ledger, sahte refit ve iid bootstrap reddi; gerçek source/model/engine/path recomputation; `test_governance_false_pass_regressions`, `test_registered_*`, `test_research_governance` |
| Portföy / ekonomi | registered portfolio execution/replay/sleeve replay, `portfolio_mtm`, portfolio/MC validators | Ortak wallet, eşzamanlı pozisyon, funding cash-time, capacity/partial fill, close reserve, liquidation/risk limits; kayıtlı sermayeye bağlı bps ölçümü; `test_registered_portfolio_*`, `test_registered_sleeve_portfolio_replay`, `test_registered_monte_carlo_evidence` |
| Tek rapor / paket / shadow geri besleme | `report_successor`, terminal/forward/independent reporting, `research_orchestrator`, shadow bundle/registry, decision evidence, SQLite/forward/parity consumers | Immutable parent delta; bütün önceki kapılar korunur; nested reference graph hash'leri; snapshot/run/parameter/profile/scope bağı; runtime bypass reddi; yeniden başlatma/idempotence; `test_research_run_v2_provenance`, `test_pipeline_*`, `test_three_reference_forward_evidence`, `test_reference_decision_evidence`, `test_shadow_*` |
| Test altyapısı ve entegrasyon | `pytest.ini`, validation requirements, CI workflow, `scripts/run_test_matrix.ps1`, property/negative fixtures | Tüm `tests/` collection; strict markers; doğru hata nedeni + pozitif kontroller; dependency tutarlılığı; araştırma ve governance matrislerine yeni regresyon dosyası eklendi |

Bu kayıt, repository'deki bütün tarihsel lab dosyalarının veya gerçek borsa
emir motorunun her satırı için yeni inceleme yapıldığı iddiası değildir. Yeni
hattın tamamı ve shadow kabul/geri-besleme tüketicileri kapsamdadır; bütün
repository testleri ayrıca entegrasyon regresyonu için çalıştırılır.

## Kapatılan bulgular

1. Native training-observation şeması dosyanın alanlarından seçilmiyor.
   Adapter zorunlu aggregate-cost biçimini ve eligible gerçek engine trade
   kümesini belirliyor. Alan silme ve boş liste ile trade gizleme reddediliyor.
2. Eski full/prefix maskeleri yalnız tutarlılık teşhisi. Causality PASS için
   seçilmiş native raw execution, gerçek kaynak erişilebilirliği ve her mumda
   future tables kesilerek trusted adapter + gerçek engine prefix replay gerekir.
   Replay gerçek selected karar/trade izine bağlıdır. Bu **bağımsız sinyal**
   testi diye etiketlenmez; ayrı oracle kapısı değişmeden kalır.
3. Native cost-stress kaynağı, claim'den önce var olmayan output ledger'ını
   plan input'u olmaya zorlamaz. Seçilmiş result → execution → ledger bağı ve
   native selector zorunludur. S1–S4 fill, fee, raw 5m slippage ve funding
   recomputation kontrolleri kaldırılmadı. Bu düzeltme mevcut adaylara stress
   PASS verilmesi değildir.
4. Registration serialize edilip güvenli atomic create-only publisher ile
   kalıcılaştırılır; serialization interruption final dosyada `{` bırakmaz.
   Eşzamanlı aynı registration idempotent; farklı içerik overwrite edilemez.
5. Aynı descriptor'lı graph düğümlerinin list-order'u novelty hash'ini
   değiştirmez. Canonical topology hesabı bounded; geçersiz/duplicate node ID,
   bilinmeyen edge endpoint ve hesap kapasitesi aşımı sessiz kabul edilmez.
   Eski manifest kendi eski hash alanında doğrulanır; geçmiş bütçe sıfırlanmaz.
6. Native execution sonucundaki immutable `RESEARCH_MORE`, ayrıca bilimsel
   kapı FAIL'i sayılmaz. Gerçek scientific gates hâlâ ayrı ve zorunludur.
7. Yeni migrasyon planında profile/parameter hash alanları ResearchRun ile
   aynı serialization alanındadır. Native `entry+horizon` saati legacy generic
   `entry+horizon-1` diye yeniden adlandırılmaz. Diagnostic profile encoding
   ve artifact içeriği kayıt sırasında doğrulanır; nested lists JSON round-trip
   yapar, cost/timing alanları contract ile tutarlıdır.
8. Önceden görülmüş veri kaybolmaz veya untouched diye etiketlenmez. Yalnız
   açıkça önkayıtlı `all_required_pass / collect_during_shadow /
   separate_explicit_authority` politikası forward eksikliğini caveat yapar.
   Hiçbir eksik tarihsel kapı bu politika ile serbest kalmaz.
9. JSON native ledger dosya adına göre yanlış artifact türüne düşmez.
   Açık `ledger_paths` rolü kullanılır. Structured registered scope aynı
   adayın run/snapshot/bundle zincirinde aynen korunur.
10. Birleşmiş parent/child raporların aynı basename'li farklı kaynakları
    immutable kopyada path-hash önekiyle ayrı saklanır. Aynı byte'lar bile
    farklı provenance yollarından gelince ayrı kalır. Symlink/escape/hash
    kontrolleri ve conflict/retry kontrolleri korunur.
11. Diagnostic native paket yalnız `SHADOW_PAUSED` audit artifact olabilir.
    Eksik gerçek risk politikası açık blocker'dır; runtime tüketimi ve latest
    activation pointer'ına ilerleme yasaktır. Audit serialization'da bundle,
    manifest ve snapshot hash/identity kontrolleri yine çalışır. Genel runnable
    paketlerde tam operational policy zorunluluğu gevşetilmedi.
12. USD drawdown bps değildir. Max-DD ve portfolio bps alanları kayıtlı
    başlangıç sermayesine göre ölçülür; aynı path'teki USD ve `equity_bps`
    çelişkisi reddedilir. MC initial-equity-bps source hesabı korunur.
13. Negatif fixture'ların amaçlanan kontrolün öncesinde rastgele bir başka
    ValueError'a takılıp yeşil görünmesi giderildi. Causality receipt/outcome,
    coverage symbol/OHLC ve drawdown grid testleri pozitif kontrol ve spesifik
    hata nedeni ile sınanır. Cost kaynak eksiği testinin adı gerçek predicate'i
    anlatır; raw-funding/slippage içerik testleri ayrıca korunur.
14. SHORT raw-prefix causality, ilk 365 günlük eğitim + 30 günlük kalibrasyon
    tamamlanmadan da gerçek ham/context verisinden açıkça sıfır setup üretir.
    Bu prefix'te fitted model veya fold kanıtı icat edilmez; normal native
    trial'ın gerçek fitted-fold zorunluluğu değişmez. Aynı üretim adaptörünün
    ayrı prefix girişinde, önkayıtlı `score_observed_prefix` zorunludur;
    `require_complete` sessizce değiştirilmez. Her iki SHORT kimliğinin gerçek
    ham warm-up verisi ve ilk gerçek fitted inference sınırının iki tarafı
    engine frame parity ile sınandı.
15. Snapshot'ın `FAILED/RESEARCH_MORE` olup aynı anda gözleme izin vermesi
    engellendi. Sabit zorunlu kapı listesine eklenen bir ekonomik/kalite
    kapısının başarısız veya eksik sonucu da izni kapatır. Producer, bundle
    builder ve runtime loader aynı tam PASS sözleşmesini uygular; yeniden
    hash'lenmiş çelişkili payload bu sınırları aşamaz.

## Son doğrulama kaydı

İnceleme kapsamındaki bilinen actionable kod/yapı bulguları kapatıldı.
Son doğrulama, bütün repository koşusu ile yalnız eski beklentileri düzeltilen
governance test modülünün tekrarından oluşur. **2.662 tekil testcase:
2.649 passed, 13 skipped, 0 açık failure/error.** Örtüşen testler tekrar
sayılmadı; tek bir sıfır-exit tam koşu yapıldığı iddia edilmez.

- Tam repository koşusu: **2.647 passed, 13 skipped, 2 failed**; 2.351,84 saniye.
  `.test_artifacts/pipeline_closure_complete_20261002.xml` ilk çıktıyı aynen
  korur. İki hata, native skorun gerçek execution artifact'ı olmadan iç
  validator'dan geçmesini bekleyen eski test assertion'larıydı. Üretim kodu
  doğru şekilde reddediyordu; güvenlik kuralı gevşetilmedi.
- Sadece bu iki test beklentisi düzeltildikten sonra **governance v2 modülünün
  tamamı: 106 passed, 1 skipped**, 49,05 saniye. Üretim kaynağı bu tekrar
  öncesinde/sonrasında değiştirilmedi.
  `.test_artifacts/pipeline_closure_governance_recheck_20261002.xml`.
  İki XML `classname::name` üzerinden ordinal, tekil eşlendi; mevcut 107
  testcase yeniden kontrol edildi ve iki başarısızlık kapandı.
- Tam koşu XML SHA256:
  `885b239ffd169ab4ec070850aef78f2119f38f5fba548fc48020c41205826202`.
  Governance tekrar XML SHA256:
  `a032cf7e272b99202090986ab48f116c24df6adfd5aa314c61a1210b0beb7378`.
- Yeni regresyonlar: `tests/test_pipeline_closure_regressions.py`; mevcut
  negative/provenance/layout regresyonları da tam koşuya dahildir.
- `python -m pip check`: `No broken requirements found`.
- Hedefli gerçek SHORT prefix/fitted-boundary kontrolü: 4 passed, 18
  deselected; SHORT model/adapter/layout regresyonları: 93 passed; snapshot,
  bundle, provenance ve migration regresyonları: 91 passed. Bu sayılar tam
  koşuyla örtüşür; tam test toplamına tekrar eklenmez.
- Test ortamı: Python 3.12.14; NumPy 2.5.3, pandas 2.3.3, scikit-learn 1.9.0,
  SciPy 1.18.1, pytest 9.1.1, Hypothesis 6.168.0, Backtrader 1.9.78.123,
  VectorBT 0.28.5, Plotly 5.24.1. NumPy/pandas kaynaklı bilinen
  `DeprecationWarning` gürültüsü final komutunda filtrelenir; warning'ler
  bilimsel strateji PASS kanıtı değildir. Paket sürümü değişikliği bu test
  ortamıyla doğrulandı diye varsayılamaz.
- Windows'ta çalıştırıldı. Platform/data/env nedeniyle skip edilen testler
  ayrıca sayılır; Linux CI veya gerçek sunucu üzerinde çalıştırılmış sayılmaz.
- 13 platform skip'inin tamamı: UNIX datagram listener 6; POSIX hard-link /
  link-unlink process-crash sınırları 6; case-sensitive filesystem semantiği 1.
  Eksik paket/veri nedeniyle sessizce atlanan bir test bu son kayıtta yoktur.
- Değiştirilen tracked source/test dosyalarının `git diff --check` kontrolü
  geçti. Tarihsel rapor/artifact değişiklikleri bunun dışında korunmuştur.
- Read-only layout envanterinde eksik canonical directory yok. Üç sınıflanmayan
  dosya, mevcut `work/llm-council/` yerel beceri kopyasıdır; aktif pipeline
  kaynağı değildir ve bu incelemede taşınmadı/silinmedi. Önceden değişmiş
  tarihsel JSON raporunun CRLF whitespace uyarısı da kanıtı yeniden yazmak için
  gerekçe sayılmadı; source/test diff kontrolleri ayrıca çalıştırılır.

Tam koşu komutu (proje `.venv` ortamı; OMP/OPENBLAS/MKL thread sayısı 1):

```text
python -m pytest tests -q -p no:cacheprovider -W ignore::DeprecationWarning --disable-warnings --tb=short --durations=10 --junitxml=.test_artifacts/pipeline_closure_complete_20261002.xml
python -m pytest tests/test_research_governance_v2.py -q -p no:cacheprovider -W ignore::DeprecationWarning --disable-warnings --tb=short --junitxml=.test_artifacts/pipeline_closure_governance_recheck_20261002.xml
```

## Sınırlar ve operasyonel sonuç

Bu inceleme kod/akış kalitesidir, mevcut üç stratejinin bilimsel veya ekonomik
onayı değildir. Gerçek risk/stop/sizing profili seçilmedi, eksik gözlem saatleri
icat edilmedi, yeni alpha veya iki yıllık authoritative araştırma çalıştırılmadı.
Gerekli gate/risk/data kanıtı eksikse sonuç NOT_VALIDATED/NON_COMPARABLE/paused
olarak görünür; bunlar yeşile boyanmadı. Eski registration, receipt, aday kimliği
ve raporlar bu değişiklikleri taşımak için yeniden yazılmadı. Değişen source/hash
için yeni immutable registration gerekir. Sunucu/live aktivasyonu ayrı yetkidir.

İnceleme öncesinden gelen kirli çalışma ağacı ve tarihsel archive değişiklikleri
korundu; bu çalışmada geniş cleanup, reset, commit veya push yapılmadı.
Sonuç, tanımlı kapsamda bilinen actionable bulguların kapanışıdır;
"gelecekte hiçbir bug çıkamaz" garantisi değildir.

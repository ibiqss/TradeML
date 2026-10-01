# Yapısal forward ve kaynak sürümleme düzeltmesi — 2026-10-01

Kapsam: mevcut araştırma hattındaki lifecycle, sabit-kural forward, kanıt
bağlama ve kaynak sürümleme eksikleri. Skill, alt agent veya yeni sohbet yok.
Yeni alpha/gerçek üçlü denemesi, kampanya reseal'i, risk profili seçimi,
sunucu kurulumu veya shadow/live aktivasyonu yapılmadı.

## Kapatılan yapısal açıklar

- Yeni önkayıtlı continuous policy bütün OOS dilimlerini **tek shared engine**
  üzerinden çalıştırır. Pending entry, açık pozisyon, cooldown, horizon
  extension ve semboller arası loss pause sınırlar boyunca korunur.
- Fold ledger'ları parent yürütmenin görünümleridir. İşlem sinyalinin bar-open
  dilimine yalnız bir kez yazılır; başka dilimde/runoff'ta kapanması kayıp veya
  ikinci işlem sayılmaz. Bütün uygun mumların karar/no-signal/blocked izi vardır.
- Gaps/runoff yeni setup açamaz; mevcut çıkışlar işlenir. Gecikme + en uzun
  horizon + broker notification kuyruğu scope/holdout sınırına sığmazsa
  lifecycle NON_COMPARABLE kalır. Açık işlem, final pending ve broker pozisyonu
  saklanır; zorunlu kapanış veya hayali sıfır getiri üretilmez.
- SHORT gerçek registered fit/calibration/inference pencerelerini kullanır.
  LONG `fixed_rule_forward_raw_execution_v1` olarak ayrı yöntemle çalışır;
  `fit_performed=false`, `refit_folds=0`. Sabit kurala sahte model eğitimi
  zorunluluğu getirilmiyor. Eski LONG model-refit talebi unsupported kalır.
- Forward algoritması ve temporal parser source pin'leri önkayıtta zorunludur.
  Yeni source ağacı/yorumlayıcı kayıtlı kodu çalıştırır; parent import/cache
  kullanılmaz. LONG, kullanılmayan ve kayıtlı olmayan SHORT bağımlılıklarını
  top-level yüklemez. Yeni motor veya ad-hoc araştırma lab'ı açılmadı.
- Validator tam clock, parent/view eşitliği, maskeler, refit/fixed-rule ayrımı,
  input roster/hash, trade identity/ownership, lifecycle ve gross broker cash
  mutabakatını kontrol eder. Governance ayrıca aynı registered ham girdilerden
  hesabı yeniden yapıp bütün persisted kanıtla karşılaştırır.
- `registered_trial_reporting --forward <request.json>` immutable base rapordan
  ayrı successor yayınlar. Parent rapor ve başka gate'ler değişemez. Hesaplanan
  OOS getiri kayıtlı eşiği aşmazsa kanıtlı FAIL; eksik lifecycle NON_COMPARABLE.
  Eski flat-fold kanıt yeni bilimsel PASS'e taşınamaz.

## Kaynak başlangıç kaydı

Kullanıcı kaynak/test/altyapı yapılandırması için **yerel commit** yetkisi verdi;
push yetkisi vermedi. `tools.prepare_source_baseline` önce kapsam ve hash
manifest'i üretir; stage/commit yapmaz. Staged kullanıcı işi varsa durur.
Sır/credential şüphesi veya link/outside path varsa reddeder. Veri, canonical
araştırma kanıtları, eski raporlar, arşiv ve mevcut silmeler kapsam dışıdır.

`.gitattributes` byte-preserving'dir: global Windows `core.autocrlf=true`
kayıtlı source hash'lerini checkout sırasında değiştiremez. Değişmemiş tracked
kaynaklar da mevcut byte snapshot'ına dahil edilir. Index blob'ları manifest
hash'leriyle karşılaştırılmadan commit tamamlanmış sayılmaz.

Bu **source baseline**'dır, tüm bağımsız veri/kanıt dosyalarını içeren temiz
release değildir. Bu dış artefaktlar yerinde kalır ve Git status'ta görünmeye
devam eder; ağacı sessizce gizleyen ignore/reset/taşıma yapılmaz.

## Doğrulama kanıtları

- `continuous_forward_final_regressions_20261001.xml`: 527 passed, 7 skipped.
- `continuous_forward_final_downstream_20261001.xml`: 162 passed.
- `continuous_forward_complete_delta_20261001.xml`: 64 passed. Gerçek raw
  LONG kayıt → durable trial → terminal report → isolated forward → governance
  successor zinciri, parent-cache reddi, incomplete tail/fake PASS ve farklı
  eşik FAIL kontrolleri dahil.
- `source_baseline_final_20261001.xml`: 29 passed; scope, secret/link koruması,
  UTF-8 yol, Windows CRLF byte korunumu ve yetkisiz index verisi reddi dahil.
- Son dört XML'in case-kimliğiyle tekilleştirilmiş birleşimi **754 passed,
  7 skipped, 0 failed/error** (761 farklı case). Yinelenen layout/baseline
  testleri iki kez yeni testmiş gibi toplanmadı.

XML dosyaları `.test_artifacts/` altındadır; test süreçleri dışında agent yoktur.
Yedi skip Windows'un POSIX/crash-recovery/case-sensitivity sınırlarıdır;
bu tur Linux CI veya bütün-depo full suite yeniden çalıştırılmadı.
Önceki bütün-depo sonucu yeni değişikliklerin bütününe aitmiş gibi sunulmaz.
`pip check`: No broken requirements found. Paket kurulumu/sürüm değişikliği yok.

## Bilimsel kanıt ve risk kararları hâlâ ayrı

Bu düzeltmeler mevcut sealed üçlüye PASS veya shadow izni vermez. Yeni yetkili
üçlü koşusu yeni kaynak hash'leriyle **yeni preregistration** gerektirir; eski
rapor/kimlik/claim/seal değiştirilmez. Gerçek geçmiş available_at eksikse
uydurulamaz. Seçili trial'ın coverage/arithmetic/independent-signal ve
önkayıtlı raw random/timing/stress kanıtları gerçek koşuda tamamlanmalıdır.
Mevcut helper kabiliyeti bunun bilimsel başarısı değildir.

Sermaye/sizing, stop politikası, cash-timed funding, capacity/liquidation ve
MC risk limitleri kullanıcıyla önkayıtlı karar ister. Bunlar bu bakımda
kendiliğinden seçilmedi. Tüm zorunlu gate'ler PASS olmadan shadow yok.

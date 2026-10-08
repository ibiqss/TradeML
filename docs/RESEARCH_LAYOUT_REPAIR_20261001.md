# Araştırma kaynak ayrımı — 2026-10-01

Bu çalışma strateji araması veya strateji kabul koşusu değildir. Başlangıç
kaynak commit'i `a47a93fa` idi. Önceden mevcut veri/rapor değişiklikleri, silinmiş
dosya kayıtları ve tarihsel araştırma kanıtları bu düzenlemeye dahil edilmedi.
Sunucuya yükleme, shadow aktivasyonu, live emir veya risk profili değişikliği yok.

## Tamamlanan kaynak sınırı

- `research/features/`: dosya okumayan saatlik/context/regime dönüşümleri.
- `research/strategies/`: sabit LONG kuralları, SHORT feature/ranker kodu ve
  mevcut üç adayın değişmeyen kimlik sabitleri.
- `research/execution/`: doğrulanmış kayıt girdileri, LONG/SHORT adaptörleri,
  mum başına tipli karar izi.
- `research/validation/`: nedensellik/muhasebe/veri, WF, Monte Carlo,
  random/timing, maliyet, ekonomi, portföy ve bağımsız-sinyal hesapları.

Kayıt/receipt/seçim/kabul otoritesi hâlâ
`analysis.strategy_factory.research_governance`; kayıtlı worker'lar ve ortak
Backtrader motoru eski sabit yollarındadır. Yeni kabul sistemi veya backtest
motoru açılmadı. Merkezi yönetişim dosyası 8.895 → 5.749 satıra ayrıldı.
Mekanik olarak taşınan 21 hesap gövdesinin AST fingerprint'i testle korunuyor.

Taşınan beş eski import yolu yeni modül nesnesine alias olur; eski/yeni yolu
kullanan kod iki farklı implementasyon veya cache görmez. Ham üretim çekirdeği
eski search/autopsy/lab modüllerini import etmez ve worker kaynak roster'ı
bunları yürütme bağımlılığı olarak pinlemez. Eski denklemlerle AST karşılaştırma
ve taze süreçte import-sınırı testi bu ayrımı kontrol eder.

## Kapanan bağlantı ve doğrulama sorunları

1. LONG bağımsız sinyal kapısı yalnız metadata karşılaştırmıyor: kayıtlı ham
   kaynaklardan ayrı uygulanmış feature/sinyal hesabını kuruyor, tüm uygun
   mumların setup/context blok kararını, ortak gerçek motorun emir/event/açık
   pozisyon/işlem defterini ve engine input hash'ini karşılaştırıyor. Geçmiş
   trade listesi referans sinyali üretmekte kullanılmıyor.
2. Referans ve motorun pinlenmiş kaynak byte'ları ayrı geçici modül alanında
   çalıştırılıyor. Cached üretim/referans fonksiyonu veya raporun seçtiği keyfi
   implementasyon bağımsız kanıt sayılmıyor. Eksik erişilebilirlik zamanı
   `NOT_VALIDATED`; bilinmeyen zaman icat edilmez.
3. Tamamlanmış SHORT sonucundaki portfolio/train eklerinin dar raw-result
   validator'ına yanlış verilmesi düzeltildi. Tam sonuç mevcut merkezi
   validator üzerinden, doğrudan dar raw örnekleri kendi sözleşmesiyle okunur.
4. WF ve bağımsız-sinyal raporları sürümlü tek-kapı parent zinciriyle birleşir.
   Parent, hash'iyle doğrulanır; kimlik, kazanan, metrikler ve ilgisiz kapılar
   değiştirilemez. Önceki kanıtlar parent zincirinden erişilebilir kalır.
   Eski successor formatlarının okuma/doğrulama kontrolleri korunmuştur.
5. Taşınan hesapların tür açıklamaları kendi modülünde çözümlenebilir; başka
   dosyanın local/global namespace'ini enjekte etmek gerekmez.

LONG bağımsız kapı yayınlama mevcut CLI'nin parçasıdır:

```text
python -m analysis.strategy_factory.registered_trial_reporting --independent request.json
```

Request, doğrulanmış seçilmiş deneme raporu için `source_report={path,sha256}`
taşır. Bu yayıncı yalnız frozen LONG kapsamındadır; SHORT için yeni, sessiz bir
genel yayınlama yeteneği varsayılmaz. Bir kapının PASS olması diğer kapıları
veya shadow/live iznini PASS yapmaz.

## Geçiş kuralı ve tamamlanmamış kapsam

Yeni kaynak yolları ve hash'ler yeni değişmez önkayıtta bulunmalıdır. Eski
registration, receipt, seal, rapor ve kaynak hash'leri bu refactor'a uydurulmaz.
Sinyal denklemleri, risk/stop/horizon ve mevcut aday kimlikleri değiştirilmedi.

Eski lab'lar topluca taşınmadı: `analysis/strategy_factory/` hâlâ tarihsel lab,
CLI ve sabit motor barındırır. Bunları arşivlemek ayrı bir hash/reference
migrasyon manifest'i ister. `analysis/research_protocol/` kanıtı, veri,
arşivler ve runtime state bir kaynak-temizliği işlemiyle silinmez/gizlenmez.
Bu çalışma bütün Git ağacının temiz olduğu iddiası değildir; yeni kaynak
değişiklikleri henüz commit edilmemiştir.

Gerçek üç adayın yeni tarihsel araştırma raporları bu çalışmada üretilmedi.
Risk profili kullanıcıyla kilitlenmeden portföy/MC kabulü ve shadow izni
üretilemez. Testler altyapının regresyon kanıtıdır, gerçek aday PASS'i değildir.
Windows'ta atlanan POSIX crash-link ve case-sensitive filesystem testleri için
Linux/ilgili filesystem koşusu ayrıca gereklidir.

## Regresyon sonucu

Sonuçlar testcase kimliğiyle tekilleştirildi: **1.217 başarılı, 7 atlanan,
0 başarısız**. Atlananların altısı POSIX link/crash sınırı, biri case-sensitive
filesystem gerektiriyor. Son tür-import düzeltmesinden sonra LONG bağımsız
replay, gerçek üç adayın sentetik raw-trial E2E'si, yönetişim, kaynak sınırları
ve WF/independent rapor zinciri tekrar koşuldu: 248 başarılı, 1 platform skip.
Üç aday E2E testi sentetik veri kullanır, gerçek tarihsel strateji kabulü değildir.

Yerel JUnit kayıtları `.test_artifacts/` altındadır:

- `research_gate_split_final_20261001.xml`
- `research_source_layout_execution_final_20261001.xml`
- `research_layout_downstream_final_20261001.xml`
- `research_layout_admission_final_20261001.xml`
- `research_layout_short_e2e_final_20261001.xml`
- `research_layout_long_equations_final_20261001.xml`
- `research_layout_smoke_final_20261001.xml`
- `research_layout_combined_gate_chain_final_20261001.xml`
- `research_layout_adversarial_final_20261001.xml`
- `research_layout_final_import_regression_20261001.xml`

Kaynak compile kontrolü, `pip check` ve bu düzenlemeye ait tracked/untracked
kaynakların whitespace kontrolü geçti. Tam repository `all` koşusu yapılmadı.
Layout envanteri hâlâ DIRTY: 231 önceden mevcut silinmiş dosya kaydı,
37.599 untracked dosya ve bu çalışma dahil 20 modified dosya var; staged dosya
yok. Yeni 34 aktif kaynak/test/doküman dosyası Git'e henüz alınmadı. Envanterde
sınıflandırılmamış üç dosya `work/llm-council/` altındaki eski yerel araç
kopyalarıdır; aktif ham strateji hattının bağımlılığı değildir.

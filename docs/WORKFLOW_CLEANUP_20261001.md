# Araştırma akışı ve çalışma ağacı bakımı — 2026-10-01

Bu kaydın ilk bakım dilimi risk profili, yeni alpha araştırması, server değişikliği veya shadow
izni değildir. Skill/alt agent kullanılmadı. Dosyalar sıfırlanmadı, toplu
silinmedi/taşınmadı, Git index'i değiştirilmedi; önceki dirty değişiklikler
korundu. Depodaki mevcut tarihsel silmeler bu bakımda yapılmadı.

Sonraki yapısal düzeltme ve kullanıcının ayrıca yetkilendirdiği yerel source
baseline kaydı [STRUCTURAL_FORWARD_REPAIR_20261001.md](STRUCTURAL_FORWARD_REPAIR_20261001.md)
altındadır. Aşağıdaki ilk-dilim eksik listesi bu sonraki işin tamamlanmış
olmadığı zamana ait başlangıç durumudur.

## Kapatılan akış sorunları

- README, proje yapısı ve zorunlu protokol artık aynı v2 yolu gösterir:
  register → execute (kendi durable claim'i) → terminal rapor/seal → validate.
  Önce elle claim almak execute ön koşulu değildir. Legacy v1 mechanism lane
  veya acceptance lab güncel runner yerine önerilmez.
- V2 count/PF gate'leri artık eğitim hariç evaluation kullanır. Native ledger'ın
  mum-açılışı sinyal etiketi kayıtlı timeframe'den nominal kapanışa çevrilir;
  headline ve gate validator aynı kohortu kullanır. Trade kimliği/getirisi
  doğru kalırken measurement saatini değiştirmek de reddedilir. Bu nominal
  saat gerçek tarihsel `available_at` kanıtı değildir.
- Yayın revizyonu `evaluation_close_clock_v2` ayrı immutable yol kullanır;
  eski JSON, claim, seal, ledger ve kanıt hash'leri yenilenmedi. Eski stored
  contract PASS güncel validator onayına sessizce devredilmez. Güncel üçlü
  indeksinde önceki full-scope/evaluation açıklama hatası açıkça düzeltildi.
- Layout denetimi v2 kayıt/kanıtları, kaynakları, eski arşivi ve yerel test
  çıktısını ayrı sınıflar. Ortam/cache/junction içeriklerini kaynak saymaz.
  `--git` pending kaynaklara SHA-256 üretir; secret/data içeriği dökmez,
  stage/commit/move/delete yapmaz. `active_source` burada arşiv dışı kaynak
  dosyasıdır; stratejinin aktif veya onaylı olduğu anlamına gelmez.
- Windows Git'in uzun WF kanıt yollarını atlaması giderildi:
  sadece bu depoda `core.longpaths=true`; inventory ayrıca komut düzeyinde
  aynı ayarı kullanır. Kontrol edilen sideways WF dizinindeki 242 dosya
  Git tarafından artık listelenebiliyor.
- Reporting regresyonları research paketine, operator/matrix sözleşmesi smoke
  paketine eklendi. Tüm `test_registered_*.py` modüllerinin curated research
  veya governance kapsamına girmesi otomatik kontrol edilir.
- Legacy testlerde eski piyasa verisinin kârı bugünkü motor için zorunlu
  PASS değildir. Parity comparator artık sabit girdiler ve beş drift ters
  örneğiyle ölçülür; kaynaktaki tarihi sayı değiştirilmedi. Rotation hedefi
  ancak tüm tanı kapıları geçerse doğrulanmış sayılır; başarısız yorum metni
  artık "hedef karşılandı" demez. Bunlar strateji kabul kanıtı değildir.
- Paketleme testi mevcut workspace readiness çıktısına bağımlı olmaktan
  çıkarıldı. İzole **paused/no-candidate** fixture kullanır; eksik readiness
  dosyasını production'ın reddetmesi ayrı ters örneklerle korunur. Gerçek
  eksik readiness için yeni PASS dosyası üretilmedi.

## Doğrulama

İlk bütün-depo koşusu: **2.469 passed, 3 failed, 13 skipped**;
`.test_artifacts/flow_hygiene_20261001_baseline.xml`.
Üç hata yukarıdaki legacy profit/parity ve workspace-bağımlı staging
testleriydi; acceptance motorunun daha kolay PASS vermesiyle kapatılmadı.

Düzeltme sonrası hedefli koşu: **247 passed, 1 skipped**;
`.test_artifacts/flow_hygiene_targeted_20261001.xml`.
Clock-binding ilavesinin sonraki regresyonu: **194 passed, 1 skipped**;
`.test_artifacts/flow_hygiene_clock_binding_20261001.xml`. Bu koşu full
parçalarındaki collection'dan sonra eklenen saat-değiştirme ters örneğini de
kapsar. Operator PowerShell smoke paketi **27 passed**; `pip check`
**No broken requirements found**. Değişen Python dosyaları compile edildi.
Dört parçalı bütün-depo koşusu: **2.505 passed, 13 skipped, 0 failed/error**.
Kanıtlar `.test_artifacts/flow_hygiene_final_shard_0_20261001.xml` ile
`flow_hygiene_final_shard_3_20261001.xml` arasındaki dört dosyadır.
Parçalar `rg --files tests -g
'test_*.py'` sıralı listesini mod-4 olarak bölüyor; dört parçada bütün
263 test modülü kapsanıyor. Bunlar test süreçleridir, alt agent değildir.

Son değişiklik/doküman/layout/regresyon paketi **44 passed**;
`.test_artifacts/flow_hygiene_final_delta_20261001.xml`. Full parça sonuçları
2.518 farklı test case içerir; delta bunlara collection sonrası eklenen
tek saat-değiştirme ters örneğini ekler. Birleşim **2.519 farklı case**,
güncel `pytest tests --collect-only` çıktısıyla **birebir aynı sayıdır**;
parçalar arasında yinelenmiş case bulunmadı. Delta testleri full toplamına
44 yeni testmiş gibi eklenmedi.

13 atlama Windows platform sınırlarıdır: altısı UNIX datagram/socket,
altısı POSIX hard-link/crash-recovery, biri case-sensitive filesystem.
Linux CI bu testleri kapsayacak şekilde tanımlıdır; bu bakımda CI'nin uzak
koşusu çalıştırılmadı ve Linux sonucu iddia edilmedi. Deprecation warning'ler
full/delta raporda `-W ignore` ile bastırıldı; uyumluluk uyarıları çözülmüş
sayılmıyor. Bağımlılık kurulumu/sürüm değişikliği yapılmadı.

## Kalan borçlar — tamamlandı diye sunulmayacak

Çalışma ağacı hâlâ **DIRTY**. İlk sınıflandırılmış Git denetiminde 1.328,
operator testinin eklenmesinden sonraki denetimde 1.329 arşiv dışı
kaynak/konfigürasyon dosyası takipsizdi. Üstelik yeni temel pipeline
modülleri de bunlara dahildir. Kod/konfigürasyon, immutable araştırma kanıtı
ve büyük veri/arşiv ayrı sürümleme paketlerine ayrılmadan yeniden üretilebilir
temiz bir release/checkout elde edilmiş sayılmaz. Tüm ağacı gizlemek,
`git add .` ile karışık toplu commit veya reset doğru çözüm değildir.

Kaynak hash'leri değiştiği için yeni yetkili koşu öncesi güncel preregistration
gerekir; önceki denemeler yeniden claim/reseal edilmez. Bu bakım yeni üçlü
deneyi veya bilimsel gate koşusu yapmadı. Üç diag13 JSON hash'i sırasıyla
`689d57312ce3e2e80bd0a640ef8119a9d80be2b7e49dd0732c9f9162ba3eb89d`,
`97dc444ee6e6b7e690637e4927aa0502f185cf899cf3b60df0ac036a9ff4d61f`,
`5a65df70c89982491fafc7e0b88cb3f0e17e4b0e4b356baa51b900e0d127ccad`
olarak kontrol edildi; değişmedi.

Legacy parent builder ayrıca salt-okunur tanı olarak tekrar çalıştırıldı:
kaynak **250 / 69.255,7499 bps**, güncel legacy üretim **259 / 67.986,6095
bps**, **9 presence farkı**, `NON_COMPARABLE`. Bu legacy replay'in güncel
girdileri eski pinned kapsamla eşit varsayılamaz; farkın tamamının nedenine
bu bakımda ayrı bilimsel doğrulama yapılmadı. 250-trade PASS iddiası yapılmadı,
referans/kâr tablosu refreeze edilmedi.
Bu değerler diag13'ün kayıtlı native raw motor sonucuyla eşitlenmez.

Testlerin yeşil olması mimarinin bütün bilimsel yeteneklerinin tamamlandığı
anlamına gelmez. Risk profili öncesinde de kalan yapısal işler var:

- SHORT WF fold'larında açık pozisyon lifecycle'ının kaybolmadan taşınması;
- sabit-kural LONG için sahte model refit olmayan forward validation;
- seçilen trial'a tamamlanmış coverage/arithmetic/independent-signal kanıtı
  ve önkayıtlı raw random/timing/stress koşularının bağlanması.

Gerçek tarihsel erişilebilirlik bilinmiyorsa uydurulamaz. Sermaye/sizing,
stop-risk politikası, funding/capacity ve MC limitleri ayrıca kullanıcıyla
önkayıtlı karardır; bu bakım onları seçmedi. Bütün zorunlu araştırma kapıları
PASS olmadan shadow gözlem izni yok; live ve sunucu aktivasyonu ayrı yetkidir.

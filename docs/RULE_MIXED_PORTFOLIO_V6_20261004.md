# Karma ham-kural sepeti — v6 altyapı kapanışı

2026-10-04. Yeni alpha/aday sonucu, shadow kabulü veya server aktivasyonu
değildir. Önceki v5 eşzamanlılık kaydı tarihsel olarak korunur; bu dilim farklı
ham programların karma yönlerini mevcut ortak-cüzdan hattına bağlar.

## Tamamlanan kapsam

`tradebotu_rule_portfolio_v1` birden fazla bounded v1 ham programını ayrı
bileşen/aday/sürüm/hash/sembol kimlikleriyle kaydeder. LONG/SHORT yönleri coin
bazında farklı olabilir. Aynı coin sinyalleri önkayıtlı bileşen önceliğiyle
yarışır; bir net pozisyon taşınır. Önceki pozisyon gerçekten kapandıktan sonra
başka bileşen karşı yönde işlem açabilir. Kaybeden sinyal veya veri nedeniyle
bloke karar maskesi izden silinmez.

Sepet yeni bir StrategyIdentity/deneydir; alt programların eski PASS ve kârları
devralınmaz. Bütün 16 bilimsel kapı ve runtime safety ortak ham yürütmeyi
doğrulamalıdır. Ayrı scalar oracle her bileşeni ve öncelik seçimini kontrol
eder. Random kontrol bileşenlerin ham sinyallerini seçimden önce randomize
eder; timing/stress/forward/joint takvim-blok MC aynı finansal yaşam döngüsünü
korur. Funding stresinde yalnız gerçekten ödenen nakit büyütülür; alacak taraf
sepetin tek yönü varmış gibi büyütülmez.

Emir/fill/trade yönü bileşenden gelir; sizing, stop, funding, teminat, exposure,
drawdown ve tasfiye bir ortak cüzdanda kalır. Component kaynak/hash'i ekonomik
girdi hash'ine ve runtime parametrelerine bağlanır. Restart/SQLite feedback
bütün bileşen kararlarını ve gerçekleşen yaşam döngüsünü tekrar üretir.
Kod kaydı değişince eski kayıt yeniden hash'lenmez; yeni v6 registration gerekir.

## Açık sözleşme sınırları

Bileşenler ortak 1h timeframe, raw alanlar, giriş gecikmesi/receipt kuralı,
sabit süreli çıkış sözleşmesi ve v2 finansal profil taşır. Farklı clock/exit
kuralları sessizce eşitlenmez veya eski aday sürümü altında değiştirilmez.
Aynı sembolde eşzamanlı hedge, farklı bileşen saat/çıkışları, context/model
join, TP/dinamik çıkış ve farklı cadence ayrı maintained capability ister.

Observed-book paper replay gerçek borsa queue/fill garantisi değildir. Eksik
receipt/book/funding/filter/tier gerçeği PASS olamaz. Yazılım testleri gerçek
sepetin kârını, araştırma kapılarını veya shadow uygunluğunu kanıtlamaz.

## Son kaynak sürümündeki testler

| Grup | Geçti | Atlandı | Yerel JUnit |
|---|---:|---:|---|
| Yeni karma sepet | 19 | 0 | `.test_artifacts/rule_mixed_v6_final_20261004.xml` |
| Ekonomik + çoklu pozisyon + observed-event | 86 | 0 | `.test_artifacts/rule_wallet_v6_final_20261004.xml` |
| Mevcut genel kural hattı | 61 | 0 | `.test_artifacts/rule_pipeline_v6_final_20261004.xml` |
| Governance/false-PASS/kontrat/runtime/operatör | 291 | 1 | `.test_artifacts/rule_governance_v6_final_20261004.xml` |
| Ortak Backtrader referans ve broker | 35 | 0 | `.test_artifacts/rule_reference_v6_final_20261004.xml` |
| **Toplam** | **492** | **1** | **0 failure, 0 error** |

Skip, case-sensitive dosya sistemi semantiği gerektiren Windows testidir.
Bağımlılık uyarıları vardır. Bu hedefli/bileşenler arası pakettir; bütün
repository için `Suite all` iddiası yoktur. Compile, değişen izlenen dosyalarda
whitespace ve güncel belgelerin yerel Markdown link kontrolü geçti.

Ara uygulama sırasında snapshot alan testler kaynak değişimini doğru biçimde
`CAPABILITY_REQUIRED` ile reddetti. Son tabloda yalnız sabit son kaynakla
yeniden koşulan regresyonlar vardır; başarısız ara kayıtlar silinmedi.

Ana protokol, kural sözleşmesi, runbook, README/AGENTS, backtest sözleşmesi,
mimari ve test matrisi v6'ya hizalandı. Eski kanıt ve arşivler değiştirilmedi.
Freeze/live yasağı korunuyor; risk profili uygulanmadı, servera bağlanılmadı.

Sonraki yetkili araştırma başlangıcı: tam hipotez/blueprint + kapsam/bütçe/
train-only seçim + supported raw program + immutable veri/profil → register
→ execute/rapor → bütün kapılar. Strateji aramak bu kapanışın içinde yapılmadı.

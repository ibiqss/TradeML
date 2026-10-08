# Kural hattı v5: ortak cüzdan eşzamanlılığı ve belge güncellemesi

Tarih: 2026-10-04. Bu bir altyapı değişiklik/test kaydıdır; strateji PASS'i,
onaylı risk profili, yeni alpha araması veya sunucu aktivasyonu değildir.
Süreç otoritesi [RESEARCH_PROTOCOL](RESEARCH_PROTOCOL.md), güncel kullanım
sırası [RULE_PIPELINE_RUNBOOK](RULE_PIPELINE_RUNBOOK.md) olarak kalır.

## Tamamlanan değişiklik

Yeni `registered_rule_execution_profile_v2` ve
`fixed_margin_mark_stop_cash_funding_v2`, sabit tek ortak-cüzdan pozisyonu
sınırını önkayıtlı `max_positions` ile değiştirir. Sembol başına bir net
pozisyon ve `max_open_stop_risk_pct` ayrıca kilitlenir. Üç coin üzerinde tek
kural programı, profil sınırları izin verdiğinde aynı anda üç pozisyon
taşıyabilir. V1 profil/rapor/receipt kimlikleri değiştirilmez; yeni alanlar
eski şemaya eklenerek geçmiş kanıt yükseltilemez.

Teminat, maliyet, maruz kalma ve planlanan stop riski; açık pozisyonları ve
bekleyen emir kalıntılarını aynı cüzdanda kapsar. Kısmi dolum bir kapanış
rezervini iki kez saymaz. Eşzamanlı girişler kayıtlı sembol önceliğine göre
değerlendirilir. Funding miktar/zaman/sinyal yönüyle her bacağa aittir; bir
bacağın stopu diğerinin korumasını iptal etmez. Tasfiye tek pozisyonun değil,
tüm cüzdanın toplam tarihli bakım teminatı ve tasfiye maliyetine bakar; tetik
sonrası tüm bacaklar kendi quote'ları izin verdiğinde kapatılır.

Binder, kontroller, merkezi governance, paketleme, observer ve runtime profil
yönlendirmeleri v2'yi tanır. Güncel yürütme sürümleri
`rule_program_economic_v5` / `rule_program_release_v5` olarak bağlanır.
Kaynak değişikliği eski kabul kaydı altında çalıştırılamaz.

## Son kaynak sürümündeki regresyon kanıtı

| Test grubu | Geçti | Atlandı | Yerel JUnit kaydı |
|---|---:|---:|---|
| Çoklu pozisyon + ekonomik + observed-event yürütme | 86 | 0 | `.test_artifacts/rule_multi_wallet_final_v5_20261004.xml` |
| Genel kural hattı, ayrık A grubu | 5 | 0 | `.test_artifacts/rule_pipeline_final_v5_a_20261004.xml` |
| Genel kural hattı, ayrık B grubu | 56 | 0 | `.test_artifacts/rule_pipeline_final_v5_b_20261004.xml` |
| Governance/kontrat/false-PASS/runtime güvenliği | 269 | 1 | `.test_artifacts/rule_concurrency_governance_final_v5_20261004.xml` |
| Operatör belge sözleşmeleri ve proje düzeni | 22 | 0 | `.test_artifacts/rule_v5_operator_docs_20261004.xml` |
| **Toplam** | **438** | **1** | **0 failure, 0 error** |

Atlanan test, büyük/küçük harf duyarlı dosya sistemi semantiğini gerektirir;
bu Windows dosya sisteminde koşul sağlanmıyor. Bağımlılık uyarıları var;
sıfır uyarı iddiası yok. Bu hedefli ve bileşenler arası regresyon kapsamıdır,
tüm repository için `Suite all` koşusu değildir. Seçili kaynakların compile
kontrolü, değişen izlenen dosyaların whitespace kontrolü ve güncel belgelerin
yerel Markdown bağlantı kontrolü de geçti.

Yeni çoklu-pozisyon modülü 30 test içerir. LONG/SHORT, üç sembol, deterministik
öncelik, toplam risk/nakit rezervi, kısmi dolum, toplam bakım-teminatı tasfiyesi,
funding ihlali, restart/dedup, SQLite yaşam döngüsü reexecution, ham deneme→
merkezi rapor/kapılar ve altı kontrol türü kapsanır. Küçük random/MC fixture
sayısı yalnız yazılım testidir; gerçek aday için protokol eşiğini düşürmez.
Eksik funding/book kaynağı içeren fixture'lar özellikle PASS alamaz.

## Belge ve eski kanıt ayrımı

Ana README/AGENTS, kaynak sahipliği, research/runbook, veri-karar-yürütme
sözleşmesi ve mimari/operasyon indeksleri güncel hatla hizalandı. Eski risk
optimizer'ı, zorunlu tek pozisyon, trade-sırası MC, uydurma EOD kapanışı ve
retired üçlüyü güncel roster gibi anlatan tarifler mevcut süreçten ayrıldı.
Tarihsel raporlar, arşivler ve değişmez araştırma kanıtları bu iş kapsamında
yeniden yazılmadı. Kirli ağacın diğer değişiklikleri korunuyor.

## Açık destek ve yetki sınırı

Tek program çoklu sembolde çalışır; programın yönü LONG veya SHORT olarak
tektir. Farklı aday programlarını/mixed yönleri ortak portföyde birleştirme,
aynı sembolde hedge, context/model entegrasyonu, dinamik/TP çıkış ve farklı
cadence ayrı capability gerektirir. Bu bakım onları tamamlamış gibi göstermez.

Hourly mum teşhisi intrabar quote sırasını geri getirmez. Observed-book paper
yürütmesi gözlenen verilere koşulludur; gerçek borsa fill/queue garantisi
değildir. Tarihsel receipt/book/funding/filter/tier eksikleri açık kalırsa
NOT_VALIDATED/NON_COMPARABLE kalır. Strateji shadow kabulü için 16 zorunlu
kapı ve hesaplanan runtime safety PASS olmalıdır; ileri pencere shadow'da
ayrıca kanıt üretir, live yetkisine otomatik dönüşmez.

Gerçek aday çalıştırılmadı; yeni risk profili uygulanmadı. Freeze, server
kurulumu/aktivasyonu ve canlı emirler değiştirilmedi.

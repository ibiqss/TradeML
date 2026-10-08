# Rejim koşullu mekanizma turu — 2026-10-06

**İlk eleme tamamlandı: 24/24 ham yürütme ve geçerli merkezi rapor, 0 finalist.**
[Sonuç ve bütün kırılımlar](../../../reports/regime_mechanism_screen_rg2b_20261006.md)
ile [immutable özet JSON](../../../research_protocol/rounds/rg2b_20261006/raw_screen_summary_v1.json).
Eğitim elemesinden aday kalmadığı için WF/random/timing/stress/MC teyidi
çalıştırılmadı. Bu ölçüm shadow kabulü değildir.

Yetkili tur: `rg2b_20261006`. BTC/ETH/SOL için 12 hipotezin iki yönü,
24 sabit ham kural. Kapsam 2024-09-21–2026-09-21; 1h.

Rejim filtresi her programın ham veriden hesaplanan koşuludur. Ledger'daki
`regime=ALL` alanı bu programları dışarıdan etiketleyen ortak kapsamdır;
`ALL`, rejim filtresinin uygulanmadığı anlamına gelmez.

## Kayıt ve düzeltme

[Önkayıtlı manifest](round_manifest.json) ve
[merkezi kayıt listesi](../../../research_protocol/plans/regime_round2b_20261006/registered_roster.json)
otoriter girdilerdir. Önceki `rg2_20261006` kaydında açıklayıcı rejim adını
ledger kapsamına yazmak bir bakımcı bağlama hatasıydı. Dört başlamış deneme
korunur; yirmi başlamamış eski kayıt bu turun yerine çalıştırılmaz. Önceki
48 deneme de korunur: toplam gerçekleşecek deneme sayısı 76. Eski kayıt,
receipt, seal veya evidence üzerinde değişiklik yoktur.

Düzeltme yalnız yeni kimlik/sürüm, blueprint ve ledger kapsamını kapsar.
Sinyal programları, eşikler, semboller, risk profili, veri ve dönemler aynıdır;
sonuca bakıp hipotez ayarlaması yapılmamıştır. Eski turun raporlama reddi
hipotezin ekonomik reddi olarak sunulmaz.

Bu sürüm, değişmeyen program/profile dosyalarını ilk turun dizininden hash ile
referanslar. Durdurulan şey eski kayıtların dispatch'idir, bu ham kural kaynakları
değil. Referanslı dosyaları taşıma/silme bu turun kaynak bağını bozacaktır.

## Ölçüm

- 10.000 USDT teşhis cüzdanı; 10 USDT sabit teminat × 5 = 50 USDT pozisyon.
- %2 mark stop, 24h süreli çıkış; gerçek zaman damgalı funding nakit akışı.
- Kapanış sonrası saatlik giriş; yön başına aynı ortak cüzdan ve en fazla üç pozisyon.
- Train sonu 2025-09-21; evaluation 2025-09-23 sonrası; holdout 2026-06-04 sonrası.
- Görülmüş tarihsel dönemlerdir; yeni/hiç görülmemiş holdout iddiası yoktur.
- Sinyal cutoff 2026-09-19T14:00Z; 50h runoff, zorla final kapatma yoktur.

İlk eleme yalnız train içinde kapanmış en az 80 işlem, sonlu net PF ≥ 1.10,
net bps > 0 ve tamamlanmış yaşam döngüsüne dayanır. En fazla iki farklı aile,
train net bps sırası ve deterministik aday-ID eşitlik bozma kuralıyla seçilir.
Evaluation sonucu başarısız seçilmiş adayın yerine başka aday seçtirmez.

Her adayın 1000 random ve 1000 takvim-blok MC protokolü önceden kilitlidir.
Bu pahalı teyit koşuları ham elemeden kalanlar içindir; ilk elemenin başarısı
kapı PASS'i değildir. Merkezi raporlar bütün zorunlu kapıları ayrı gösterir.

## Kabul sınırı

Tarihsel gerçek erişim/receipt, kitap derinliği ve tarihli borsa kuralları bu
turda tamamlanmış değildir. Sonuçlar koşullu teşhistir: **SHADOW_PAUSED**.
200 USDT profilindeki ekonomik kabul ve bütün 16 kapı ayrı kanıt gerektirir.
Sunucu, canlı emir, aktivasyon veya yeni veri indirme yapılmaz.

Bu tur 100 fikirlik evrenin tamamı değil; trend onarımı, aralık kabulü,
başarısız sınır taşması, yön başlangıcı, şok tepkisi, peer yayılımı/göreli
fiyat ve funding dönüşü ailelerinden ilk rejim-koşullu örneklerdir.

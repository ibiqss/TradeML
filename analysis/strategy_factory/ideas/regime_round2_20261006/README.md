# Rejim koşullu mekanizma turu — 2026-10-06

**DURDURULDU / KAPSAM BAĞLAMA HATASI.** Bu metnin aşağısı ilk önkayıt
niyetini korur; yeni aktif tur değildir. Ledger kapsamı yanlış etiketlenmiştir.
Dört başlamış deneme korunur, yirmi başlamamış kayıt çalıştırılmaz.
Sinyal/risk/dönem değişmeden yeni kimliklerle
[düzeltilmiş tur](../regime_round2b_20261006/README.md) önkayıtlandı.
İlk kayıt/claim/kanıtlar yeniden yazılmadı; başarısız rapor kâr onayı değildir.

Bu turun otoritesi `round_manifest.json` ve ona bağlı 24 yeni v2 kayıttır.
Önceki iki turdaki 48 deneme arşiv ve canonical kayıtlarında korunur; toplam
görülmüş deneme bütçesi72. Yeni ek bütçe24, 12 sabit hipotezin LONG/SHORT
tarifidir. Aynı davranışın yakın varyantları ortak ailede sayılır; 24 bağımsız
ekonomik mekanizma iddiası yoktur. Başlangıç fikir evreni mevcut100'lü katalogdur.

| Hipotez | Beklenen davranış | Koşul |
|---|---|---|
| C201 | Trendde kısa ortalamanın geri kazanımından sonra devam | Yönlü / normal oynaklık |
| C202 | Daralan aralıktan yönlü kırılımın devamı | Yönlü / normal oynaklık |
| C203 | Eski sınır süpürülüp içeride kapanınca ters tepki | Nötr-geçiş / normal oynaklık |
| C204 | Yeni yön rejiminde fiyat kabulü | Yeni yön / normal oynaklık |
| C205 | Trendde büyük karşı gövde geri alınınca devam | Yönlü / normal oynaklık |
| C206 | Yönlü fiyat şokundan sonra sınırın aşılması | Yönlü / yüksek oynaklık |
| C207 | Sert karşı hareket ve red fitilinden sonra tepki | Yüksek oynaklık |
| C208 | Hacim teyitli aralık dışına yerleşmenin devamı | Nötr-geçiş / normal oynaklık |
| C209 | BTC yönüne göreli gerilik ve yerel teyitten sonra katılım | BTC yönlü / normal; yerel ters değil |
| C210 | BTC yeni yöne geçince nötr ETH/SOL'un yerel dönüşü | BTC yeni yön, yerel nötr |
| C211 | ETH liderliğine göre gerideki BTC/SOL'un katılımı | Yerel ters değil / normal oynaklık |
| C212 | Son gerçekleşmiş funding yoğunluğu ve ortalama geri kazanımı | Yerel ters değil / normal oynaklık |

Her program setup/trigger/confirmation/invalidation, context/clock ve süreli
çıkışı tam olarak içerir. C209/C210 BTC'yi kendisini takip eden hedef olarak
işleme sokmaz; C211 ETH'yi kendi liderliğini takip eden hedef saymaz. Bu
davranış ortak üç-coin evreninde açık kurallardan doğar, sonuca göre coin
seçiminden değil. Funding ve fiyat örüntüleri aktör/likidasyon olayı kanıtı değildir.

Kapsam: 2024-09-21 16:00 UTC → 2026-09-21 16:00 UTC (bitiş hariç), 1h,
BTC/ETH/SOL. Train ilk bir yıl; evaluation ve son30% holdout önceki çalışmalarda
görülmüştür. Native sabit `fixed_price_regime_v1` ile BTC ve yerel durumlar
ham kaynakta üretilir; hazır etiket dosyası yürütmeye verilmez.

Onaylı araştırma cüzdanı10000USDT; sabit10USDT teminat×5 =50USDT pozisyon,
%2 mark stop, 24h sabit next-open çıkış. Aynı anda en fazla3 pozisyon ve
sembol başına1, ortak nakit/funding/tasfiye modeli. Önceki yüzde risk
sınırları, fee/slippage ve funding korunur. Son sinyal cutoff'u
2026-09-19 14:00 UTC; en uzun kayıtlı gecikme kontrolü için50h runoff bırakır.

İlk aşama bütün24 kayıtlı ham koşu ve central terminal rapordur. Shortlist
yalnız train'den seçilir: en az80 kapalı işlem, sonlu net PF>=1.10,
net_bps>0 ve bitmiş lifecycle. En fazla2 farklı aile; sıralama sum_net_bps,
eşitlik candidate_id. Evaluation/holdout sonuçları shortlist'i değiştirmez;
başarısız teyitten sonra holdout'a göre başka adaya geçilmez.

Her aday için1000random+1000MC ve timing/stres/forward protokolü kayıt öncesi
kilitlendi. Bu hesaplar ilk ham taramanın hepsinde otomatik tüketilmez; ancak
train shortlist ve açık teyit incelemesinden sonra çalıştırılabilir. Eksik
kontroller NOT_VALIDATED kalır. Gerçek historical receipt/book/tier kanıtı
olmadığından bu tur diagnostic'tir; shadow/live izni üretmez. Gerçek200USDT
profil ve bütün16 kapı ayrı önkayıtlı doğrulama gerektirir.

Kaynaklar ve sabit kimlikler manifest içindedir. Gerekçeler kendi saatlik
hipotezlerimizdir; [Time Series Momentum](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum)
aileyi araştırmak için kavramsal kaynak olup bu tariflerin başarısını göstermez.
[Binance market-data sözleşmesi](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)
funding kaynağının sağlayıcı tanımıdır.

Kayıtlı roster: `analysis/research_protocol/plans/regime_round2_20261006/registered_roster.json`.
Her adayın terminal artifact bağlantısı:
`analysis/research_protocol/rounds/rg2_20261006/terminal/`.
Bilimsel JSON ve Markdown raporları central `reports_v2` altında üretilir;
bu README rapor veya kabul otoritesi değildir. Sunucu değişikliği yapılmadı.

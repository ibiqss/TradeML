# Akış ve bağlam odaklı araştırma haritası

2026-10-06. Araştırma tasarımıdır; bulunan alpha veya shadow onayı değildir.
Üst otorite docs/RESEARCH_PROTOCOL.md ve bakımlı merkezi v2/v7 hattıdır.
Yeni Python, özellik, motor, kapı, kaynak sağlayıcı veya kabul politikası yok.

## Temel soru

Hangi gerçekleşen akış, hangi pozisyon/likidite bağlamında sonraki fiyat
hareketi hakkında maliyet sonrası bilgi taşıyor? Tek başına bir fiyat eşiği
veya yüksek alış deltası yeterli açıklama değildir. Akışın büyüklüğü/yönü,
fiyatın verdiği cevap, pozisyon değişimi ve devamlılık ayrı ölçülür.

Cont–Kukanov–Stoikov'un kısa aralıklı ABD hisse senedi çalışması, en iyi
alış/satış seviyelerindeki emir akışı dengesizliği ile derinliği birlikte
inceler: https://arxiv.org/abs/1011.6402. Bu çalışma kripto 1h alpha kanıtı
değildir. Bizim saatlik gerçekleşmiş agresör deltası da makaledeki limit
ekleme/iptal ve en iyi kademe OFI ölçümüyle aynı şey değildir.

## Ayrı ve yanlışlanabilir araştırma soruları

| Soru | Eldeki ölçüm | Karşılaştırma / sınırlama |
|---|---|---|
| Akışa fiyatın kabulü veya direnci | Perp delta/quote, OHLCV, OI | Aynı fiyat/aktivite kuralından akış/OI koşulunu çıkar; AS11 ilk kayıtlı dilim |
| Baskı devam ediyor mu, sönüyor mu? | Gecikmeli perp delta/quote dizisi | Tek güçlü saat karşısında kalıcı baskı; saat içi işlem sırası bilinmiyor |
| Büyük ve küçük işlemler aynı yönde mi? | 10k/50k büyük işlem alanları ve toplam delta | Sabit parasal bantlar actor/kurum kimliği veya coinler arası eşit büyüklük değildir |
| Pozisyon birikimi ve taşıma maliyeti | OI, son gerçekleşmiş funding, premium | OI iki taraflıdır; geçmiş funding gelecekteki ödeme tahmini değildir |
| Spot–futures aynı hareketi destekliyor mu? | Spot/perp delta ve fiyat | Gerçek ortak kısa kapsam ayrı kaydedilir; yaklaşık267 gün iki yıllık kanıt değildir |
| BTC hareketi/akışı ETH–SOL'a taşınıyor mu? | BTC/SELF kapanmış fiyat, rejim ve delta | Ortak saatlik ilişkiyle liderlik iddia edilmez; gecikme ve saat sözleşmesi önkayıtlı olmalı |
| Aynı baskı farklı likiditede farklı mı? | Saatlik depth1% notional/imbalance özetleri | Sadece doğrulanmış ortak kapsam; tam L2, kuyruk veya gerçek fill kanıtı değil |
| Zorunlu pozisyon kapanışı sonrası onarım var mı? | OI düşüşü ve fiyat/akış vekilleri | Sürekli USD-M liquidation kaynağı yok; gerçek liquidation iddiası desteklenmiyor |

Bunlar sekiz bağımsız keşif veya sekiz onaylı mekanizma değildir; ilişkili
hipotez aileleridir. Her yeni varyant, hata ve yeniden deneme toplam araştırma
geçmişinde kalır. Her soruyu tek dev AND filtresine eklemek yerine katkısını
ayrı eşlenik karşılaştırmayla sınarız. Coin ve sabit native rejim ayrımları
önceden tarif edilmeden sonuçtan seçilmiş kurtarma filtresi yapılamaz.

## İlk dilim: Q18 / AS11

İki agresör yönü x iki fiyat cevap durumu x üç OI durumu =12 mekanizma.
Dört aynı-veri/fiyat/aktivite karşılaştırıcısıyla toplam16 önkayıtlı raw koşu.
Akış yönünde anlamlı ilerleme ACCEPT, zayıf/ters cevap RESIST vekilidir.
RESIST gözlenmiş pasif absorption, emir yenileme veya iptal kanıtı değildir.
ANY temel akış/fiyat adayını, BUILD ve REDUCE ek OI koşulunu sınar.
Mevcut fixed6h çıkış,2%mark stop, cash funding ve finansal sınırlar değişmez.

Fiyat ve akış aynı kapanmış üç saatte ölçüldüğünden nedensel yön saptanamaz.
Sınanan şey bir sonraki uygulanabilir girişten sonraki net sonuçtur; geçmiş
olay hareketi kâr olarak yazılmaz. Önce ham veri -> her-bar karar -> mevcut
execution -> kapanmış ledger. Hazır işlem listesi veya olay getirisi yeterli
değildir. Train-only seçim, tüm varyantlar terminal olduktan sonra yapılır.

Veri snapshot'ı eski ve tarihsel collector receipt'leri bilinmiyor. Diagnostic
bağlam yeni gerçek alınma saati üretmez; PIT ve shadow kabulü NOT_VALIDATED
kalır. Güzel train sonucu tüm bilimsel/portföy kapılarının PASS'i değildir.
Yeni zaman dönemi veya source hash değişimi yeni kayıt gerektirir.

Risk, server/live, campaign ve eski aday/kanıt kimlikleri değişmedi. Sepet
AS9'daki seçim-yok/NaN serialization hatası ekonomik sonuç olarak yorumlanmaz;
bakım yetkisi ayrı istenmiştir. AS11 tek programdır; bozuk sepet retry'ı değil.

# Hikâye taslağı (kullanıcı onayı bekliyor; getirilere bakılmadı)

Tercüman: `tools/market_story.py` (4 saatlik pencere → kim ne yapıyor + bağlam). Pencere etiketleri: yeni long, pasif long, short kapanışı,
yeni short, pasif short, long temizliği, alıcı emiliyor, satıcı emiliyor, sakin; etiket: spot alıyor/perp satıyor (ve tersi).
Bağlam: trend (UP/DOWN/RANGE), 30 günlük aralıkta konum (TOP/MID/BOTTOM), funding (HOT/COLD), perakende (RETAIL_LONG/SHORT).

| # | hikâye | sıralama (son 24–48 saat) | bağlam | kim sıkışıyor | beklenti |
|---|---|---|---|---|---|
| L1 | Sağlıklı devam | önce long temizliği, sonra yeni/pasif long + spot da alıyor | trend UP, funding HOT değil | geri çekilmede satanlar | long, 72 s |
| L2 | Kapitülasyon dibi | ≥2 long temizliği yüksek hacimle, ardından satıcı emiliyor | konum BOTTOM | panikle satanlar | long, 24–72 s |
| L3 | Short sıkışması | 48 saatte yeni/pasif short birikmiş ama fiyat düşmüyor (satıcı emiliyor / sakin), sonra ilk short kapanışı | funding COLD veya RETAIL_SHORT | yeni short'lar | long, 24–72 s |
| L4 | Gerçek para spot'tan | 48 saatte ≥2 kez spot alıyor/perp satıyor, fiyat tutuluyor ya da yükseliyor | funding HOT değil | perp short'ları | long, 72 s |
| S1 | İçi boş yükseliş | yükseliş yalnız short kapanışıyla, yeni long yok | trend DOWN, funding ısınıyor | geç kalan long'lar | short, 72 s (K2'ye yakın) |
| S2 | Tepede dağıtım | ≥2 alıcı emiliyor (alıcı vuruyor, fiyat çıkmıyor) | konum TOP, RETAIL_LONG | tepeden alanlar | short, 24–72 s |
| S3 | Geç kalan kaldıraç | yeni long + spot satıyor/perp alıyor | trend UP, konum TOP, funding HOT, RETAIL_LONG | kaldıraçlı perakende | short 24 s / long bacağında çıkış |
| S4 | Sağlıklı düşüş | önce short kapanışı (tepki), sonra yeni short | trend DOWN, funding COLD değil | tepki alıcıları | short, 72 s |

Ölçüm (onaydan sonra ön kayıt): yalnız seçim dönemi (2022-03 → 2025-10) açılır, son 11 ay kapalı kalır; her hikâye için ileri getiri, aynı ay /
aynı yön rastgele giriş şans testi, gün kümeli t, Holm (8 hikâye).

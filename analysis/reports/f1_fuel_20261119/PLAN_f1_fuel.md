# H1 "Yakıt bitti": kalabalığın kırılgan pozisyonu temizlenince F1 koşusunun kalanı zayıflar mı — ön kayıt (2026-11-19, sonuçlardan önce)

## Mekanizmadan gelen gerekçe
Bilinen (`f1_win_anatomy_20261112`, `f1_cushion_20261112`, `hl_positions_20261113`, `hl_cohorts_20261113`): F1 günlerinde kalabalık fiyat aleyhine
gidince ekleyemiyor (yastık yok); kalabalık tarafında tasfiye olağanın ~5 katı; karşı taraf 1 M USD üstü hesaplar; kalabalık bir durumdur, kişi
grubu değil; F1'in kârı az sayıda uzun koşudan gelir ve koşuyu neyin bitirdiği bilinmiyor. Önceki testler tasfiyeye yakınlığı **ertesi gün** için
denedi (ayırmadı). Burada soru başka: koşunun içinde kalabalığın kırılgan (tasfiyeye yakın) pozisyonu tepe değerinin yarısına inince, yani
"tasfiye yakıtı" tükenince, F1'in o koşudaki kalan getirisi düşer mi? Kullanıcı 2026-11-19: "F1'in neden kâr ettiği bağlamından hareket edelim".

## Veri ve pencere
- Hyperliquid günlük görüntüleri: `analysis/reports/hl_positions_20261113/raw/daily.csv` (tools/hl_positions.build_daily çıktısı, 2025-07-29 →
  2026-10-14, 331 geçerli gün; görüntü gece yarısından ≤ 6 s sonra). **2026-10-15 sonrası kullanılmaz** (ileri test penceresi,
  `PLAN_forward_small_load.md`).
- F1 yönü ve epizotlar: `research_core.crowd_targets(s, 0.75)`, BTC / ETH / SOL. Fiyat `rc.lab().fr[s]["close"]` (00:00 kapanışları).

## Tanımlar (sabit)
- s = F1 hedefinin işareti (D günü). Kalabalık tarafı: s < 0 → long, s > 0 → short.
- **FRAG(D)** = B1 + B2 + B3 (hesap değeri < 100 bin USD) dilimlerinin kalabalık tarafındaki, tasfiye fiyatı fiyata %10'dan yakın notional (USD,
  `near10`), **D − 1 etiketli görüntüden** (karar anında bilinen; D görüntüsü dakikalar sonra alındığı için kullanılmaz).
- Epizot: aynı işaretli sıfır olmayan F1 hedefinin kesintisiz günleri; k = epizot içi gün sırası (giriş günü k = 1).
- **PEAK(D)** = epizotun 1..k günlerinin FRAG değerlerinin en büyüğü (geçerli olanlar). **Q(D) = FRAG(D) / PEAK(D)**, yalnız k ≥ 2 ve FRAG(D) geçerli.
- **Temizlenmiş gün**: Q(D) ≤ 0.5. Diğer geçerli k ≥ 2 günler: temizlenmemiş.
- R(D) = s · (c[D + 24 s] / c[D] − 1) (birim, yalnız fiyat). RE(D) = s · (c[epizot sonu + 24 s] / c[D] − 1) (koşunun kalanı).

## Testler ve hüküm (önceden yazılı beklenti: temizlenmiş günler daha zayıf)
- **T1 (birincil):** ortalama R(temizlenmiş) − ortalama R(temizlenmemiş) < 0. Haftalık blok bootstrap (2000 çekiliş, tohum 20261119), tek yönlü
  p = P(fark ≥ 0). **Destekleniyor:** fark < 0 ve p ≤ 0.10 ve pencerenin iki yarısında (tarih medyanında bölünür) fark ayrı ayrı < 0.
  **Desteklenmiyor:** fark ≥ 0. Arası **belirsiz**.
- **T2 (doz):** Spearman ρ(Q, R) > 0 beklenir (Q düştükçe R düşer); %90 blok bootstrap aralığı raporlanır.
- **T3 (koşunun kalanı):** ortalama RE(temizlenmiş) − ortalama RE(temizlenmemiş), epizot kümeli bootstrap; betimleyici.
- İkincil yakıt ölçüleri (betimleyici, hüküm yok): (b) kalabalık tarafı küçük hesap toplam notionalının epizot tepesine oranı ≤ 0.5;
  (c) 1 M USD üstü hesapların bizim taraftaki net notionalının epizot tepesine oranı ≤ 0.5 (büyükler kâr alıyor).
- Kural benzetimi (betimleyici, karar değil): F1, temizlenme görülen gün sıfırlanır ve epizot bitene kadar düz kalır; `crowd_economics.coin_book`
  maker modeli, aynı pencerede Sharpe / getiri / DD F1 ile yan yana. Pencere 14 ay ve araştırmanın test dönemini kapsar; bu benzetim kabul
  kapısı değildir. T1 destekleniyorsa bir sonraki adım ayrı ön kayıtlı ileri test / paper izlemedir.

## Güç ve sınırlar
331 gün, 509 F1 coin-günü (k ≥ 2 olanlar daha az), Ekim–Aralık 2025 boşluğu. Etki küçükse görülemez; "desteklenmiyor" etkinin olmadığını
kanıtlamaz. Hyperliquid kalabalığı Binance'inkiyle düzeyde örtüşmüyor (yalnız günlük değişimde); kalabalık tarafı F1'in (Binance) yönünden alınır.
F1 long günlerinde küçük hesaplar mutlak olarak long'dur (kalabalık "short" = olağandan az long); sonuçlar yöne göre ayrıca raporlanır.

## Nedensellik
FRAG yalnız D − 1 görüntüsünden; PEAK yalnız 1..k günlerinden. Test: D sonrası görüntüler bozulunca Q(D) değişmez.

Araç `tools/f1_fuel.py`, testler `tests/test_f1_fuel.py`. Çıktı `RESULTS_f1_fuel.md` + `raw/`.

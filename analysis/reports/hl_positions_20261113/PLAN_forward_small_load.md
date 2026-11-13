# İleriye dönük plan — küçük hesap yükü ve F1'in ertesi günkü sonucu (2026-11-13; ileri veri görülmeden yazıldı)

**Kaynak.** [RESULTS_hl_positions.md](RESULTS_hl_positions.md), S3 (b): F1 coin-günlerinde, bir önceki günün Hyperliquid görüntüsünde küçük hesapların (hesap değeri < 100 bin USD) kalabalık yönündeki net dolar payı ile F1'in 24 saatlik getirisi arasında ρ = +0.11 [%90: +0.01, +0.21]; üçte birlik gruplarda ortalama R −38 / −1 / +35 bps (129'ar coin-gün). Bu ilişki için önceden beklenti yazılmamıştı ve sekiz ölçüden biriydi; örneklem içi ve sonradan görülmüş bir gözlemdir.

**Amaç.** Aynı ilişkiyi, bugün sabitlenen tanımla, henüz analiz edilmemiş günlerde tek seferlik sınamak. İşlem kuralı değildir; doğrulanırsa ayrı ve önceden kayıtlı bir boyutlandırma çalışmasının gerekçesi olur.

## Sabit tanım (değiştirilmez)
- `tools/hl_positions.py` içindeki `prev_CN_small`: D−1 gününün görüntüsünde B1 + B2 + B3 dilimlerinin −s · `NET` toplamı; yalnız F1 D−1'de de aynı yöndeyse geçerli. Görüntü kuralı aynı (gece yarısından sonraki 6 saat içinde alınmış olmalı).
- Gruplar, örneklem içi üçte birlik eşiklerle **sabit**: düşük ≤ −0.0136, yüksek > +0.0468, arası orta. Eşikler ileri veriyle yeniden hesaplanmaz.
- R = s · (c[D+24 s] / c[D] − 1), F1 yönü `research_core.crowd_targets` (eşik 0.75), BTC / ETH / SOL.

## İleri pencere
- İlk gün **2026-10-15** (örneklem içi analiz 2026-10-14'te bitti). 2026-10-15 → 2026-11-12 görüntüleri indirildi ama F1 sonucuyla hiç eşlenmedi; yalnız 2026-11-12 günü hesap büyüklüğü tablosu olarak görüldü.
- Değerlendirme **tek seferdir**: geçerli `prev_CN_small` değeri olan F1 coin-günü sayısı ilk kez 150'ye ulaştığında (örneklem içi hızla yaklaşık 4–5 ay). Daha önce bakılmaz; bakılırsa bu plan geçersiz sayılır ve raporda yazılır.

## Ölçüt
- Birincil: ortalama R(yüksek) − ortalama R(düşük). Haftalık blok bootstrap (2000 çekiliş), tek yönlü p = P(fark ≤ 0).
- İkincil: Spearman ρ(`prev_CN_small`, R).
- **Doğrulandı:** fark > 0 ve p ≤ 0.10 ve ρ > 0. **Doğrulanmadı:** aksi. Ara hüküm yok.
- Güç notu: örneklem içi fark 73 bps; 150 coin-günde bu büyüklükte bir fark bile ancak sınırda görülebilir (beklenen t yaklaşık 1.3). Doğrulanmaması ilişkinin olmadığını göstermez; yalnız bu veriyle gösterilemediğini gösterir.

## Birlikte izlenecek durum göstergesi (hüküm değil)
- Kalabalık long iken (F1 short) 1 M USD üstü hesapların bizim tarafta olduğu coin-gün payı. Örneklem içi %88. İleri pencerede en az 60 böyle coin-gün biriktiğinde pay %70'in altındaysa "F1'in dayandığı düzen değişmiş olabilir" notu düşülür ve kullanıcıya bildirilir.

## Uygulama
Arşiv her gün güncellenir ve kalıcıdır; ayrı bir toplayıcı gerekmez. Değerlendirme günü: `tools/fetch_hydromancer.py` ile yeni günler indirilir, F1 verisi yenilenir, `tools/hl_positions.py` ileri pencereyle çalıştırılır. Araçta ileri pencere seçeneği o gün eklenir; tanımlar bu belgedeki gibidir.

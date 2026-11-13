# Plan — Hyperliquid'de kim hangi tarafta? (2026-11-13; tüm veri indirilmeden ve sonuçlardan önce yazıldı)

**Soru.** F1'in "kalabalığı" hesap sayısıdır; kimin ne kadar parayla hangi tarafta olduğunu göstermez. Hyperliquid'in hesap bazlı günlük pozisyon görüntüleriyle: (1) oradaki kalabalık Binance'tekiyle aynı mı, (2) kalabalığın karşısında kim var, (3) hesap büyüklüğüne göre konumlanma ve tasfiyeye yakınlık F1'in sonucuyla ilişkili mi, (4) büyük F1 günlerinde kim pozisyon azaltıyor, kim tasfiye oluyor?

**Tür.** Betimleyici ve açıklama amaçlı. İşlem kuralı yok, deneme defterine satır yazılmaz, bu çalışmadan kural türetilmez. Dönem 13–14 ay olduğu için burada görülen hiçbir ilişki tek başına kural gerekçesi olamaz.

**Görülen.** Yalnız bir gün (2026-11-12) erişim denemesi sırasında hesap büyüklüğüne göre tabloya döküldü: küçük hesaplar long ağırlıklı, 1 M USD üstü hesaplar net short çıktı. Bu gün F1 verisinin bittiği tarihten (2026-10-14) sonradır ve analize girmez. Beklentiler bu tek günden etkilenmiş olabilir; aşağıda açıkça yazılıdır.

## Veri
- `data/snapshots/hydromancer_20261113/perp/` (kaynak: Hydromancer Reservoir, `tools/fetch_hydromancer.py`, manifest sha256): her gün bir görüntü, hesap × piyasa başına satır; BTC / ETH / SOL. 2025-07-29 → 2026-11-12, 420 gün; 2025-10-24 → 2025-12-15 arası 51 gün ve 2025-08-01 yok.
- `.../liquidations/`: Hyperliquid'in tüm tasfiye dolumları, cüzdan adresiyle, 2025-07-28'den.
- F1 yönü ve fiyat: `research_core` (2026-10-14'e kadar). Örtüşen dönem 2025-07-29 → 2026-10-13.
- **Zaman.** Görüntünün anı dosya adındadır (`snapshot_ms`). F1 kararı gün D 00:00 UTC'dedir. Gün D etiketi: `snapshot_ms`, D 00:00 ile D 06:00 arasındaysa D'nin görüntüsüdür; değilse o gün atlanır ve sayısı raporlanır. Görüntü karardan birkaç dakika sonra olabilir; bu yüzden F1 sonucuyla ilişki (S3) hem aynı günün hem **bir önceki günün** görüntüsüyle raporlanır; ikincisi gecikmesiz bilgi sayılır.

## Tanımlar (gün D, coin başına)
- Büyüklük dilimleri, `account_value` (USD): **B1** < 1 bin, **B2** 1–10 bin, **B3** 10–100 bin, **B4** 100 bin–1 M, **B5** ≥ 1 M. Küçük = B1 + B2 + B3. `account_value` hesabın o teminattaki marjıdır, toplam serveti değildir; sınırlama olarak yazılır.
- `HL_ACC` = ln(long hesap sayısı / short hesap sayısı): Binance oranının karşılığı.
- `NET_b` = (dilim b'nin long notionalı − short notionalı) / piyasanın toplam long notionalı. Dilimlerin toplamı sıfırdır.
- `ACC_b` = dilim b içinde ln(long hesap / short hesap).
- Tasfiyeye yakınlık `NEAR10_b,yön`: dilim b'nin o yöndeki notionalının, likidasyon fiyatı o günkü Binance kapanışına %10'dan yakın olan payı (likidasyon fiyatı boş olan pozisyonlar paydada kalır, payda sayılmaz). Ayrıca %5 için `NEAR5`.
- F1 günü: F1 hedefi sıfır değil; yön s, kalabalığın yönü −s. `CROWD_NET_b` = −s · `NET_b` (artı = dilim kalabalığın tarafında). R = s · (c[D+24 s] / c[D] − 1).

## Sorular ve önceden yazılan beklentiler

**S1 — Aynı kalabalık mı?** Coin başına `HL_ACC` ile Binance ln(`count_long_short_ratio`) (D 00:00) arasında Spearman korelasyonu: düzeyler ve günlük değişimler. Beklenti: pozitif (düzey ≥ 0.3). Bybit sonucu etkinin borsaya özgü olmadığını göstermişti.

**S2 — Karşı taraf kim?** Tüm günlerde ve F1 günlerinde dilim başına ortalama `NET_b`, `CROWD_NET_b`, `ACC_b`. Beklenti (tek günden etkilenmiş): F1 günlerinde `CROWD_NET` küçük dilimlerde pozitif, B5'te negatif; B5'in bizim tarafta olduğu F1 coin-günü payı %50'nin üstünde.

**S3 — F1'in sonucuyla ilişki.** F1 coin-günlerinde R ile: (a) −`CROWD_NET_B5` (büyük hesaplar bizim tarafta), (b) `CROWD_NET_küçük`, (c) kalabalık yönündeki küçük hesapların `NEAR10` değeri. Spearman korelasyonu ve üçte birlik gruplarda ortalama R. Beklenti: (c) pozitif (kalabalık tasfiyeye ne kadar yakınsa F1'in kazancı o kadar büyük); (a) ve (b) için beklenti yok.

**S4 — Büyük günlerde kim çıkıyor?** Örtüşen dönemdeki F1 coin-günleri R'ye göre en iyi %10 ve en kötü %10. Her grup için: D → D+1 arasında dilim başına `CROWD_NET` değişimi ve kalabalık yönündeki notionalın değişimi; o 24 saatte kalabalık yönünde tasfiye edilen USD'nin dilimlere dağılımı (tasfiye dolumu adresi, D görüntüsündeki dilimiyle eşlenir; eşleşmeyen pay ayrıca yazılır). Beklenti: en iyi günlerde tasfiyenin çoğu küçük dilimlerde, B5 kalabalık yönünde net azalmıyor.

## Belirsizlik ve hüküm
Haftalık blok bootstrap (2000 çekiliş; aynı haftanın tüm coin-günleri bir blok), %90 aralık. Dönem ikiye bölünür: boşluk öncesi (2025-07-29 → 2025-10-23) ve sonrası (2025-12-16 → 2026-10-13).
Bir beklenti **destekleniyor** sayılır: işaret beklenen yönde, %90 aralık sıfırı (S2'deki pay için %50'yi) dışlıyor ve iki alt dönemde de aynı işarette. Aksi "desteklenmiyor" ya da "belirsiz". Coin bazında ayrım raporlanır.

## Sınırlar (önceden)
- Başka bir borsa ve başka bir kullanıcı kitlesi; F1 Binance verisiyle işlem yapıyor.
- 13–14 ay, yaklaşık 370 gün; F1'in aktif olduğu coin-gün sayısı birkaç yüz.
- Bir cüzdan bir kişi değildir (alt hesaplar, kasalar, piyasa yapıcılar). Büyük dilimde HLP gibi kasalar bulunabilir; en büyük 20 adresin payı ayrıca raporlanır.
- Arşivin tüm günleri 2026-10-15'te yeniden üretildi; eski sürümle karşılaştırma imkânı yok.

Araç `tools/hl_positions.py`, testler `tests/test_hl_positions.py`. Çıktı `raw/hl_positions.json`, `raw/daily.csv`, `raw/f1_days.csv`.

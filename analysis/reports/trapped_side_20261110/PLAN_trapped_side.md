# Plan — sıkışan taraf: fiyat aleyhine giderken kaldıraç büyüyor (2026-11-10; sonuçlardan önce yazıldı)

**Fikir.** CELL_DN_LV'nin özü: fiyat bir tarafın aleyhine giderken o taraf OI ile pozisyon büyütüyor ve funding ödemeye razı. Bu taraf ya pes edip pozisyonu kapatacak ya da tasfiye olacak; bu akış fiyatı aynı yönde iter. Burada rejim şartı yok, iki yön var ve kural baştan 16 coinde test edilir.

**Fark.** K2 (kullanıcı kapattı) düşüş trendinde *yükselişe* short'tu; burada fiyat *zaten aleyhte* giderken pozisyon artıyor. Market story testleri 4 saatlik pencerede funding şartı olmadan yapıldı (0/32); bu kurallar 72 saatlik pencere, funding şartı ve 16 coin içerir. Örtüşme olabilir; sonuç bunu dikkate alarak okunur.

**Görülen.** CELL_DN_LV sonuçları (çekirdekte pozitif, altlarda rastgele düzeyi, 2025-26 pozitif). Kurallar bu bilgiden etkilenmiş olabilir; en iyi sonuç PAPER-İZLEME.

## Kurallar (coin başına, 00:00 UTC, 72 s tutma, coin başına tek pozisyon)
r72z = 72 s log getiri / (günlük σ · √3); P(OI) = `oi_72h_z`'nin kendi önceki 365 gününe göre yüzdeliği; funding = `funding_z`.

| kural | koşul | yön |
|---|---|---|
| TRAPPED_LONGS | r72z ≤ −1, P(OI) ≥ 0.80, funding > 0 | short |
| TRAPPED_SHORTS | r72z ≥ +1, P(OI) ≥ 0.80, funding < 0 | long |
| LONGS_PAYING | r72z ≤ −1, funding ≥ 1 (OI şartı yok) | short |

## Evren ve maliyet
BTC, ETH, SOL + AVAX, LTC, DOT, NEAR, BCH, TRX, ATOM, ETC, XRP, BNB, DOGE, ADA, LINK (16). Taker, taraf başı 5 bps; stres 10 bps. İşlem bazlı hesapta funding yok. Günlük portföy: coin başına eşit ağırlık, funding dahil. Dönem 2022-03 → 2026-10-14.

Araç `tools/trapped_side.py`, testler `tests/test_trapped_side.py`.

## Karar (önceden sabit, 16 coin havuzu)
**PAPER-İZLEME**, hepsi birden:
1. En az 30 işlem.
2. Ortalama net > 0; haftalık kümelenmiş tek yönlü p, üç kuralın ailesinde BH q ≤ 0.20 ve p ≤ 0.10.
3. Aynı coin / ay / yön rastgele giriş kontrolü p ≤ 0.10.
4. half1, half2, test ortalama netleri ≥ 0.
5. Maliyet stresinde ortalama net > 0.
6. Çekirdek (BTC/ETH/SOL) ve alt grup ortalama netleri ayrı ayrı ≥ 0.

Aksi RED. Kurallar ve eşikler sonuçtan sonra değiştirilmez. Geçen kural için F1 ve TREND_LONG korelasyonu ile portföy katkısı raporlanır; paper önerisi kullanıcı onayı ister.

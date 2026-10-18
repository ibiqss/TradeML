# Likidite süpürmesi / eşit tepe-dip (kullanıcının paylaştığı kurallar) — ön kayıt (2026-10-18, sonuçlardan önce)

Kaynak: kullanıcının paylaştığı 6 kural (stoplar tepe üstü / dip altında birikir; eşit tepe-dip mıknatıstır; fitille delip geri kapanırsa süpürme,
ötesinde kapanırsa kırılım; stop fitilin ötesine, hedef karşı likidite; fiyat likiditeden likiditeye gider).
Önceki ilgili testler (V4 haftalık süpürme, M2 likidasyon süpürmesi, V2 başarısız müzayede) sabit süre tutuyordu; eşit-seviye kümesi, fitil-stop ve
karşı-likidite hedefi hiç test edilmedi. Araç `tools/liquidity_sweep.py`. BTC/ETH/SOL perp, veri 2022-03-01 → 2026-10-14.

## Tanımlar (nedensel)
- Pivot tepe: j barının tepesi önceki ve sonraki k barın tepelerinden büyük; ancak j+k barı kapanınca bilinir. Pivot dip ayna.
- Aktif seviye: bilinen, son 200 bar içinde oluşmuş ve o zamandan beri delinmemiş pivot.
- Eşit tepe havuzu: yeni bilinen pivot tepe, aktif bir pivot tepeye göre %tol içinde → havuz seviyesi = ikisinin büyüğü; delinene kadar aktif. Dip ayna.
- Klasik seviyeler (kontrol): önceki gün tepe/dip (PDH/PDL), önceki hafta tepe/dip (PWH/PWL).
- Zaman dilimi: 1h ve 4h (00:00 UTC hizalı). Giriş: sinyal barının kapanışından sonraki barın açılışı. Yol: 5m barlar; stop ve hedef aynı 5m barda
  ise önce stop; açılış stopun ötesindeyse açılıştan dolum.

## A — Bağlam testi (kural 3 ve 6: mıknatıs)
Her gün 00:00'da coin başına: en yakın aktif eşit havuz E (bir yanda) ve karşı yanda en yakın aktif tek pivot P. Sonuç: 14 gün içinde ilk E'ye mi değildi.
Driftsiz rastgele yürüyüş tabanı: P(E önce) = d_P / (d_E + d_P). Fazlalık = ortalama(sonuç − taban); drifti iptal etmek için E üstteyken ve alttayken ayrı
hesaplanıp ortalanır. SE: aylık blok bootstrap (1000). Ana nokta 1h / k 3 / tol %0.10; diğer ızgara noktaları raporlanır. "Mıknatıs" iddiası için fazlalık > 0 ve
%95 aralık 0'ı içermemeli.

## B — İşlem kuralları (kural 4 ve 5)
- S1 eşit-havuz süpürmesi (dönüş): bar tepesi aktif eşit tepe havuzunun üstüne çıkar ve kapanış altında kalır → SHORT. Stop = bar tepesi × 1.0005.
  Hedef = girişin altındaki en yakın aktif eşit dip havuzu, yoksa en yakın aktif tek pivot dip; yoksa işlem yok. Dip ayna → LONG.
- S2 eşit-havuz kırılımı (devam): kapanış havuz seviyesinin ötesinde → kırılım yönünde. Stop = sinyal barının karşı ucu × 0.0005 tampon.
  Hedef = ötedeki en yakın aktif seviye (havuz, yoksa tek pivot), yoksa 2R.
- S3 klasik seviye süpürmesi (kontrol): S1 kuralları, havuz yerine PDH/PDL veya PWH/PWL.
- Ortak: coin başına strateji içinde tek pozisyon; stop mesafesi < %0.25 veya giriş anında ödül/risk < 1 ise işlem yok; zaman stopu 168 saat.
  Maliyet gidiş-dönüş 20 bps (K2C4 ile aynı). Boyut: işlem başı risk sabit (stopta kayıp = 1R); sonuçlar R ve günlük MTM getiri (coin başı 1/3,
  işlem başı %1 risk, kaldıraç en çok 3).
- Izgara (sabit): S1 / S2 = zaman dilimi {1h, 4h} × k {3, 5} × tol {%0.10, %0.25} (8); S3 = {PDH/PDL, PWH/PWL} × {1h, 4h} (4).

## Kabul
Driftsiz martingalede her stop/hedef kuralının brüt beklenen R'si 0'dır → boş hipotez brüt ortalama R = 0.
Aile başına seçim döneminde (2022-03 → 2025-10) en iyi net-R ızgara noktası seçilir. Kabul: seçimde net ortalama R > 0 ve gün kümelenmeli t ≥ 2
(Holm, 3 aile), iki yarıda da (2024-01 bölünmesi) net > 0, son 11 ayda (2025-11 → 2026-10-14) net > 0, ızgaranın seçim medyanı net > 0.
Long/short ayrı raporlanır (kripto drifti long'u şişirir). Kabul eden olursa CROWD + K2C4 + TREND_LONG üçlüsüne eşit risk eklemesi ayrıca raporlanır.

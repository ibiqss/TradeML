# K2/C4 bağlam katkı ayrıştırması — plan (2026-10-13, sonuç hesaplanmadan)

Soru (dış review): getiriyi trend + fiyat tetiği zaten sağlıyor mu; OI / CVD / funding / taker / Coinbase üstüne bilgi ekliyor mu,
yoksa örneklemi küçültüp birkaç güzel işlem mi bırakıyor? Keşif seviyesi; K2/C4 bu veride seçildi, sonuçlar kanıt değil.

Veri ve yürütme: review düzeltmeleri sonrası (commit 490b9781) özellikler; `tools/k2c4_core.execute` (coin başına tek pozisyon,
yapısal stop 24h ucu, 20 bps, funding). Araç `tools/k2c4_ablation.py`. Her varyant kendi başına yürütülür. Ana tutma 72 saat
(K2 ve C4); K2 için 168 saat ikincil tablo. Kurulum penceresi W = 12 saat (k2c4_core ile aynı).

## Bileşenler
- K2 (SHORT): T = TSMOM ≤ −0.5; P = 72h getiri z ≥ 0.5 (trende karşı hareket); TR = kapanış < önceki 4h dip (tetik);
  OI = OI 72h z ≥ 0.5; FU = funding z ≥ 0; TK = taker alış 4h < 0.5; CB = Coinbase primi z ≤ 0 (USDT/USD düzeltmeli).
- C4 (yön d = işaret(TSMOM)): T = |TSMOM| ≥ 0.5; P = 72h getiri z·d ≤ −1.5; TR = önceki 4h ucunu d yönünde geri alma;
  CVD = perp CVD 72h z·d ≤ −0.5; OI = OI 72h z ≥ 0.

## Varyantlar
- K2: T+TR (yalnız trend + tetik) · T+P+TR (taban) · taban+OI · taban+FU · taban+TK · taban+CB · TAM (hepsi) ·
  TAM−OI · TAM−FU · TAM−TK · TAM−CB · TAM tetiksiz (kurulum mumunda giriş).
- C4: T+TR · T+P+TR (taban) · taban+CVD · taban+OI · TAM (CVD+OI) · TAM tetiksiz.

## Raporlanacaklar (her varyant; tam dönem 2022-03 → 2026-10, eğitim < 2024-07, test ≥ 2024-07)
İşlem sayısı (elenen fırsat = tabandaki işlem − varyanttaki işlem), net bps, kazanma, 7 günlük bloklara göre kümelenmiş t,
7 günlük blok bootstrap %90 güven aralığı (1000 yeniden örnekleme, seed 20261013), test dönemi coin kırılımı,
test dönemi ortak cüzdan rastgele zamanlama null'u (aynı bağlam, aynı sayıda karar, aynı yürütme, 500 çekiliş).

## Önceden sabit yorum kuralı
Bir bileşen "bilgi ekliyor" = (a) tabana eklenince hem tam dönem hem test net bps artıyor VE (b) TAM'dan çıkarılınca hem tam dönem hem
test net bps düşüyor. Biri tutup diğeri tutmazsa "karışık", ikisi de tutmazsa "eklemiyor". Bu bir geçme şartı değil; bileşenin
yanında elenen fırsat sayısı ve güven aralıkları birlikte raporlanır. Tetik için aynı kural TAM ile TAM tetiksiz karşılaştırmasıyla.

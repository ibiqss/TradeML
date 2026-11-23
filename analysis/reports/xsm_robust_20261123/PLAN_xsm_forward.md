# XSM ileri test — ön kayıt (2026-11-23, ileri veri görülmeden)

Kaynak: [RESULTS_xsm_robust.md](RESULTS_xsm_robust.md). XSM_7D_K4 parametre sağlamlığından kaldı (PBO 0.70); topluluk fikri sonuca bakılarak
çıktı. Bu ön kayıt, ikisinin de yalnız **ileri veriyle** değerlendirileceği kuralları sabitler. Tarihsel veriyle yeniden ayar yapılmaz.

## Kitaplar (kurallar donuk)
- **XSM_7D_K4**: skor `r7 / σ30` (σ30 = 30 günlük günlük getiri std, en az 20), uygunluk ≥ 30 gün geçmiş + 30 günlük medyan hacim ≥ 10 M USD,
  Pazar 00:00 UTC en iyi 4 long / en kötü 4 short, her biri ±1/8; STOP50 (girişe göre ±%50, hafta boyu); taker 5 bps; gerçek funding;
  delist cezası %1. Evren: tüm Binance USDⓈ-M USDT perpetual.
- **XSM_ENS**: aynı skor ve uygunluk; k ∈ {3, 4, 5, 6, 7, 8} × dengeleme günü ∈ {Pzt..Paz} = 42 alt kitap, her alt kitap ±1/(2k) ağırlıklı ve
  kendi STOP50'li; günlük net = 42 alt kitabın eşit ortalaması (alt kitaplar arası netleştirme yok, maliyet ihtiyatlı).
- Her ikisi **sıfır portföy ağırlığı**; H paper'ı değişmez.

## İleri dönem
Başlangıç: kaydedicinin sunucuda ilk tam karar günü (deployments.jsonl'daki kurulum anından sonraki ilk 00:00 UTC). İlk değerlendirme en erken
26 hafta sonra; tam karar 407 gün (`min_trl`) dolunca.

## Karar kuralları (önceden)
- **Takip geçerliliği** (her iki kitap): (a) paper seçimleri araştırma kodunun aynı günlerdeki seçimiyle %100 aynı; (b) model dolumlu paper günlük
  net − araştırma yeniden hesabı ortalama |·| < 5 bps/gün; (c) gözlenen stop kayması (izleyicinin fiyatı vs seviye) medyanı ≤ 100 bps.
  Biri bozulursa önce kayıt düzeltilir; sonuç sayılmaz.
- **Ağırlık verme (26 hafta sonra, ayrı onay):** ileri dönemde H + 0.5 × kitap'ın H'ye eşleştirilmiş Sharpe kazancı > 0 **ve** kitabın kendi
  ileri Sharpe'ı > 0 **ve** XSM kolu düşüşü −%30'u görmedi. İki kitap da geçerse ENS tercih edilir (gün şansına kapalı). Ağırlık 0.5 ile başlar.
- **Kapatma:** kitabın 0.5 ölçekli ileri düşüşü −%30'u aşarsa kitap kapanır (kayıt sürebilir, ağırlık verilmez).
- Hiçbir ara bakışta eşik değiştirilmez; ara raporlar yalnız betimleyicidir.

## Kayıt
`tools/xsm_paper.py` (+ `tests/test_xsm_paper.py`); durum `/var/lib/tradebot/xsm_paper` (kurulum kullanıcı onayıyla, ayrı adım).

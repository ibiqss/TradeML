# Plan — kalabalığı sayıyla değil zararıyla tanımlamak (2026-11-13; sonuçlardan önce yazıldı)

**Soru.** Hyperliquid'in hesap bazlı görüntülerinde henüz kullanılmayan üç bilgi var: giriş fiyatı, cüzdanın geçmiş kâr-zararı, tasfiye fiyatı. (A) Kalabalık zarardayken F1 daha mı iyi çalışıyor? (B) Geçmişte kaybeden cüzdanların net pozisyonu, hesap sayısından daha temiz bir "kalabalık" ölçüsü mü? (C) Gerçek tasfiye fiyatlarının fiyata yakın yığılması ertesi günün hareketini söylüyor mu?

**Tür.** Betimleyici ve açıklama amaçlı. İşlem kuralı yok, deneme defterine satır yazılmaz, kural türetilmez. 13–14 aylık veriyle hiçbir ilişki tek başına kural gerekçesi olamaz.

**Görülen.** Aynı veriyle `hl_positions_20261113` yapıldı (hesap büyüklüğü, tasfiyeye yakınlık toplamı, büyük günlerde kim çıkıyor). Giriş fiyatı ve cüzdan kâr-zararı hiç kullanılmadı. Tasfiyeye yakınlığın küçük hesaplardaki toplam payı F1'in gününü ayırmadı (ρ ≈ 0); C'nin beklentisi bu yüzden düşüktür.

**Dönem.** 2025-07-29 → 2026-10-14. Sonraki günler `PLAN_forward_small_load.md` için dokunulmadan bırakılır.

## Tanımlar (gün D görüntüsü; görüntü kuralı öncekiyle aynı)
- Mark = |notional| / |size|. Coin'in günlük HL fiyatı = o günkü mark'ların medyanı. İleri getiri `fwd` = ln(HL fiyatı D+1 / D), yalnız D+1 ardışık ve geçerli bir görüntüyse.
- **A — acı.** Pozisyonun gerçekleşmemiş getirisi u = yön · (mark / giriş − 1). Küçük hesaplar (hesap değeri < 100 bin USD) için, her yönde ayrı: `UW` = zarardaki (u < 0) notionalın payı; `U` = notional ağırlıklı ortalama u. F1 günlerinde kalabalığın yönündeki değer alınır.
- **B — kaybedenler / kazananlar.** Cüzdanın günlük yaklaşık kâr-zararı = Σ coin (D'deki pozisyon × (HL fiyatı D+1 − D)), BTC + ETH + SOL; gün içi alım-satım görülmez. Son 60 takvim günündeki geçişlerin toplamı / aynı günlerdeki brüt notional toplamı = `ret60`. En az 20 geçişi olan ve D'de pozisyonu bulunan cüzdanlar `ret60`'a göre üçe bölünür: alt üçte bir **KAYBEDENLER**, üst üçte bir **KAZANANLAR**. Sıralama yalnız D'ye kadar bilinen fiyatları kullanır. `NETL`, `NETW` = grubun (long − short notional) / piyasanın toplam long notionalı.
- **C — tasfiye haritası.** `DOWN5` = tasfiye fiyatı mark'ın %0–5 altında olan long notional / toplam long notional; `UP5` = tasfiye fiyatı %0–5 üstünde olan short notional / toplam long notional.
- Kontroller (Binance kapanışları): r72 = son 72 saat getirisi, r30 = son 30 gün getirisi, σ = günlük getirinin 30 günlük std'si, |r24| / σ.
- F1 günü, yön s, R: önceki çalışmalarla aynı.

## Beklentiler (sekiz birincil test)
| # | test | örneklem | beklenen |
|---|---|---|---|
| A1 | ρ(bir önceki günün kalabalık yönü `UW`'si, R) | F1 coin-günleri | > 0 (kalabalık zarardayken F1 daha iyi) |
| A2 | A1, s · r72 etkisi çıkarılmış (sıra regresyonu artıkları) | F1 coin-günleri | > 0 (momentumdan bağımsız kalmalı) |
| B1 | F1 günlerinde −s · `NETL` ortalaması ve −s · `NETW` ortalaması | F1 coin-günleri | kaybedenler kalabalığın tarafında (> 0), kazananlar karşıda (< 0) |
| B2 | ρ(`NETL`, fwd) | tüm coin-günler | < 0 (kaybedenlerin tersine gitmek) |
| B3 | B2, r72 ve r30 etkisi çıkarılmış | tüm coin-günler | < 0 |
| B4 | Kalıcılık: `ret60` ile sonraki 30 günün aynı ölçüsü arasında cüzdanlar arası ρ (30 günde bir oluşturma tarihi; ortalama ve pozitif tarih sayısı) | cüzdanlar | > 0 |
| C1 | ρ(`DOWN5` + `UP5`, \|fwd\| / σ), \|r24\| / σ etkisi çıkarılmış | tüm coin-günler | > 0 |
| C2 | ρ(`DOWN5` − `UP5`, fwd), r72 etkisi çıkarılmış | tüm coin-günler | < 0 |

Bilgi amaçlı (hükme girmez): aynı gün sürümleri, `NETW` ile fwd, `U` ile R, üçte birlik grup ortalamaları, coin ve alt dönem ayrımı, kaybeden / kazanan grupların sonraki 30 gündeki ortalama getirisi.

## Belirsizlik ve hüküm
Haftalık blok bootstrap (2000 çekiliş), %90 aralık; alt dönemler boşluk öncesi / sonrası. Bir beklenti **destekleniyor**: işaret beklenen yönde, %90 aralık sıfırı dışlıyor, iki alt dönemde aynı işaret. Sekiz test birlikte okunur: hepsi boş olsa bile birinin şansla "destekleniyor" çıkma olasılığı yaklaşık üçte birdir; tek bir pozitif sonuç bu yüzden zayıf sayılır.

## Sınırlar (önceden)
- Kâr-zarar günlük görüntüden yaklaşık hesaplanır; gün içinde açılıp kapanan pozisyonlar ve üç coin dışındaki işlemler görünmez.
- B'de kaybeden grubu tanım gereği yakın geçmişte ters tarafta kalanlardır; düşen piyasada long'lar kaybeden olur. Bu yüzden B2 tek başına momentumdan ayırt edilemez; asıl test B3'tür.
- Başka borsa, kısa dönem, cüzdan ≠ kişi (önceki raporla aynı).

Araç `tools/hl_cohorts.py`, testler `tests/test_hl_cohorts.py`. Çıktı `raw/hl_cohorts.json`, `raw/coin_days.csv`.

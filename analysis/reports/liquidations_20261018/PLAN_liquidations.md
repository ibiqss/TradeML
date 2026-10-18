# Gerçek likidasyon verisiyle zorunlu akış testleri — ön kayıt (2026-10-18, veri inmeden ve sonuçlardan önce)

Veri: cryptohftdata.com Binance USD-M likidasyonları (Binance `forceOrder` yayını; sunucu toplayıcımızla birebir aynı olduğu doğrulandı),
BTC/ETH/SOL, 2025-06-28 → 2026-10-14 (fiyat verisi `refresh_20261014` ile sınırlı). Araç `tools/liquidations_edge.py`.
Taraf: SELL emri = long tasfiyesi, BUY emri = short tasfiyesi. USD = dolan miktar × ortalama fiyat.
Dönemler (16 ay ikiye bölünür, ızgara araması yok; eşikler aşağıda sabit): KURMA 2025-06-28 → 2026-02-28, TEST 2026-03-01 → 2026-10-14
(test bir kez açılır). Uyarı: kısa geçmiş; kabul edilen her şey en fazla paper adayıdır.
Ölçüler (saatlik, nedensel): LL / LS = saatlik long / short tasfiye USD'si; z = log(1 + USD) değerinin son 30 günlük (720 saat, en az 240) dağılımına göre z'si
(o saat dahil değil); saat getirisinin σ'sı son 30 günün saatlik getiri std'si.

## LQ1 kaskad dönüşü (zorunlu satıcı / alıcı tükendi → geri dönüş)
Saat h kapandığında: z(LL) ≥ 3 ve saat getirisi ≤ −1.5σ → LONG; ayna (z(LS) ≥ 3 ve getiri ≥ +1.5σ) → SHORT. Giriş h+1 açılışı. Tutma ana 24 s, ikincil 4 s.
Coin başına çakışma yok. Maliyet taker 5.5 bps/taraf (gerçek ücret + spread) + funding.
Kabul: KURMA ve TEST'te ayrı ayrı ≥ 20 işlem, net ortalama > 0 ve aynı coin / aynı ay / aynı yön rastgele giriş ortalamasından yüksek; iki dönem birleşik
gün kümeli t ≥ 2. 24 s ana test; 4 s yalnız rapor.

## LQ2 CROWD katmanı (kalabalık tasfiye ediliyor mu?)
CROWD F1 (eşik 0.75) karar günü, son 24 saatte kalabalığın tarafındaki tasfiye payı: kalabalık long ise LL / (LL + LS), short ise LS / (LL + LS).
Pay ≥ 0.65 → kalabalık ezilmeye başlamış, bizim yönümüz teyitli → boyut × 1.5; pay ≤ 0.35 → tasfiye bizim tarafımızda (biz sıkışıyoruz) → × 0.5; arası × 1.
Kabul: risk eşitli F1'e göre KURMA'da ve TEST'te Sharpe ≥ F1 + 0.05.

## LQ3 K2C4 kötü günleri (betimleyici)
K2C4'ün günlük MTM'sinin en kötü %5 günü ile aynı gün / önceki gün kendi tarafındaki (short için LS, long için LL) tasfiye z'si; önceden uyarı verip vermediği.

## Ek (2026-10-18, LQ1 sonucu "2 işlem" görüldükten sonra, LQ1b getirileri görülmeden)
LQ1 eşiği (log1p USD'nin z'si ≥ 3) fiilen ulaşılamaz çıktı (BTC en yüksek 2.96; log dönüşümü kuyruğu bastırıyor) → 16 ayda 2 işlem, "yetersiz örnek".
Yalnız olay SAYILARINA bakılarak (getirilere bakılmadan) yüzdelik tanım seçildi:
- LQ1b: saatlik LL > önceki 720 saatin (en az 240) %99 yüzdeliği ve saat getirisi ≤ −1.5σ → LONG; ayna (LS > %99 ve getiri ≥ +1.5σ) → SHORT.
  Olay sayısı (çakışma öncesi) BTC 167 / ETH 154 / SOL 174. Giriş, tutma (24 s ana, 4 s rapor), maliyet ve kabul kuralları LQ1 ile aynı.
LQ2 ve LQ3 değişmez (sonuçları görüldü: LQ2 reddedildi, LQ3 uyarı yok).

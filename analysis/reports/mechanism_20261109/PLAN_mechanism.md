# Plan — F1'in mekanizması: 3 soru (2026-11-09; sonuçlardan önce yazıldı)

Veri görüldü: F1 ve son 11 ay onlarca kez kullanıldı; olumlu sonuçlar bağımsız doğrulama sayılmaz. Parametre aramak yok. Envanter: kalabalık oranını hedef alan tahmin, F1'e aynı maruziyette fiyat kontrolü ve kazanç günü özellik karşılaştırması daha önce yapılmamış. Kod `tools/crowd_mechanism.py`, testler `tests/test_crowd_mechanism.py`. F1 = `research_core.crowd(0.75)`; maker modeli, REAL_USDT_BNB, 2022-03 → 2026-10-14.

## S1 Kalabalık verisinin bağımsız katkısı
Aynı 00:00 kararı, 24 s tutma, SMA boyutu ve maliyetle, karar anında bilinen fiyat verisiyle kontroller. Katılım F1'den türetilmez: aktif gün = |sinyal|, kendi önceki 365 günündeki (en az 120) değerlerin üst p'si; p = F1'in **önceki** 365 gündeki aktif gün payı (ısınmada 0.5).
- MOM24: yön = 24 s getiri işareti; büyüklük |24 s getiri / 30 gün σ|.
- MOM72: aynı, 72 s.
- TREND_SMA: yön = 200 gün SMA tarafı; büyüklük |24 s getiri / σ|.
- PRICE_PROXY: yalnız geçmiş getirilerle (1, 4, 24, 72, 168 s) yuvarlanan regresyonun tahmin ettiği z24 (eğitim önceki 365 gün, hedefi kalabalık); z24 dağılımına ölçekli; F1 eşiği. Girdi fiyat, eğitim hedefi kalabalık.
Ölçüt: F1 günlük neti = a + dört kontrol, Newey-West 10 gecikme. **Bağımsız katkı KANIT**: tüm dönem alfa t ≥ 2 ve alfa half1, half2, test'te > 0. Aksi ZAYIF veya YOK.
Plasebo (zaman kaydırmanın rejim hizasını bozması giderilir): epizot takvimi ve boyut kuralı sabit; epizot yönleri aynı coin içinde (SMA rejimi, 24 s getiri işareti) hücrelerinde karıştırılır, 300 çekiliş. Zamanlama hâlâ kalabalıktan gelir; bu test yalnız yön bilgisini ölçer.

## S2 Büyük kazançların anatomisi (betimleyici, kural yok)
En iyi 20 ve en kötü 20 gün, en iyi / en kötü %5 gün, tüm aktif günlerle karşılaştırılır. Kaç farklı epizottan geldiği ve 20 günlük tarih listesi (BTC getirisi). Özellikler karar anında bilinir (00:00): aktif coin sayısı, üçü aynı yön, |z24|, epizot yaşı, kalabalık yığılma Δz24, pozisyon yönünde 24/72 s getiri, tsmom ve funding_z, oi_72h_z, rv7_rv90, volume_z, taker. Aynı sayıda rastgele aktif gün çekilişiyle (2000) iki yönlü p, özellik ailesinde BH. Sonuçtan kural türetilmez.

## S3 Kalabalığın geleceği
Hedef y_h = ln(oran(t+h)) − ln(oran(t)), h = 24, 72 s, 00:00 satırları, coin başına. Aylık yeniden eğitim, yalnız geçmiş (eğitim satırlarında t + h, ay başından önce); ilk tahmin en az 365 gün eğitimle.
Modeller: M0 değişim yok; M1 geçmiş değişimin devamı; M2 ortalamaya dönüş (ln oran − 90 gün ortalama); M3 yalnız fiyat (5 getiri, rv7_rv90); M4 kalabalık + fiyat (M2 + M3 + z24 + Δz24); M5 M4 + oi_72h_z, funding_z, taker_buy_24h, volume_z, toptrader_z.
Ölçüt: M0'a göre OOS R² (havuz, coin, yıl). Mekanik pay: Δz'nin 90 günlük pencere kaymasından gelen kısmının varyans payı.
**Aşama kapısı:** M4'ün R²'si, max(M2, M3)'ün üzerinde ve fark için %90 güven alt sınırı > 0 (durağan blok, 20 gün), h = 24. Geçmezse PnL aşaması **yapılmaz**.
PnL (kapı geçerse): ŷ24 × işaret(z24) (tahmini yığılma), epizot başında kendi önceki 365 gününün medyanıyla karşılaştırılır; `high` / `low` epizotları kontra getirisi, `high` epizotları F1'e karşı paired bootstrap; taker 20/40 bps. PAPER-İZLEME: P ≤ 0.10, half1 / half2 / test kazancı ≥ 0.

F1'i değiştirmenin tek gerekçesi yukarıdaki kuralları geçen bir sonuç olur; o durumda bile önce ayrı kuru hesap.

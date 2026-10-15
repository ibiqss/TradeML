# CROWD kararları hangi bağlamda iyi / kötü çalışıyor — ön kayıt (2026-10-15, sonuçlar hesaplanmadan)

Amaç: Daha önce filtre olarak tek tek denenen bağlam verilerini (OI, funding, top trader, taker, premium, DVOL...) bu kez aynı CROWD_MA200
kararları üzerinde tek tabloda koşullu olarak ölçmek. Kural değişmez; çıktı yalnız "hangi koşulda kalabalık işlemi kazanıyor" haritası ve
ölçütü geçen koşullar için forward'da izlenecek filtre adayları. Görülmüş dönem → keşif. Araç `tools/crowd_context.py`.
Veri: refresh_20261014 + newdata_20261014 + usdtusd_20261014 (combo_context_study.build, 2022-03 → 2026-10-14), BTC/ETH/SOL.

## Birim
Coin-gün, CROWD_MA200 ağırlığı ≠ 0 olan her 00:00 kararı. Sonuç = o kararın 24 saatlik net getirisi (ağırlık/3 × fiyat getirisi − funding −
10 bps/taraf ağırlık değişimi), crowd_basket.daily_book aritmetiğiyle.

## Bağlam değişkenleri (karar anında bilinen, combo_context_study tanımları)
Kalabalık yönüne göre işaretlenenler (kalabalık yönü = −işlem tarafı; pozitif = bağlam kalabalıkla aynı yönde):
funding_z, toptrader_z, taker_buy_24h − 0.5, taker_ls_24h (log), premium_z, basis_z, cb_premium_z, ret_72h, tsmom.
İşaretsizler: oi_24h_z, oi_72h_z, dvol_pct90, rv7_rv90, volume_z, |z24| (kalabalığın aşırılığı).
Toplam 15 değişken.

## Ölçüm
Her değişken için aktif kararlar havuzunda (3 coin) tam örneklem üçte birlikleri; alt / orta / üst ortalama net (bps); üst − alt farkı ve
30 günlük blok bootstrap %90 GA (1000); iki yarı (2022-03 → 2024-06, 2024-07 → 2026-10) farkı; coin bazında fark işareti; BH-FDR (15 test).
"Yararlı koşul" = GA sıfırı dışlıyor + iki yarıda aynı işaret + 3 coinin en az 2'sinde aynı işaret + BH q ≤ 0.10.
Yararlı çıkan koşul kuralı değiştirmez; yalnız bir sonraki adımda ayrı ön kayıtla "filtre" olarak forward'a aday olur.

## Ek (2026-10-15, P3 sonucu görüldükten sonra, kullanıcı isteği): altcoinler dahil kapsamlı harita
P3 sonucu: 15 değişkenden yararlı çıkan yok. Bu ek, altcoinleri iki yoldan katar; tanımlar aşağıda sabit, P3 sonuçlarına göre ayarlanmadı.
Coin evreni: REF (BTC/ETH/SOL) + 13 altcoin (crowd_multicoin_20261015, FIL yok). C grubu dahil değil.
Birim kümeleri: U1 = P3 kararları (BASE); U2 = 13 altcoinin kendi sinyali (BASE) kararları; U3 = 13 altcoinin BTC sinyali (BTCSIG_BTCREG) kararları.
Coin bazında bağlam (tüm coinlerde aynı tanım; altcoin verisi Vision 1h mum + 5m metrics + funding): oi_72h_z (OI değeri 72s log değişimi z),
funding_z (24s funding toplamı z), toptrader_z, taker_buy_24h − 0.5, volume_z (24s quote hacim z), rv7_rv90, ret_72h, tsmom, abs_z24.
Kesit (piyasa geneli) bağlam, her 00:00'da 16 coinden (kararı veren coin hariç):
- breadth_crowd: kalabalık yönünde |z24| > 0.5 olan diğer coinlerin oranı (kalabalık yönü = −işlem tarafı; U3'te BTC'nin kalabalık yönü)
- others_z: diğer coinlerin z24 ortalaması × kalabalık yönü
- breadth_oi: diğer coinlerin oi_72h_z ortalaması
- breadth_funding: diğer coinlerin funding_z ortalaması × kalabalık yönü
İşaret kuralı P3 planıyla aynı (yönlü değişkenler kalabalık yönüyle çarpılır). Ölçüm aynı (üçte birlikler, 30 günlük blok bootstrap, yarılar,
BH-FDR her birim kümesinde ayrı). Coin tutarlılığı: U1'de 3 coinin ≥ 2'si; U2/U3'te 13 coinin ≥ %60'ı aynı işaret.
"Yararlı" ölçütü aynı; yararlı çıkan kesit bağlam, P3'e filtre/boyut adayı olarak ayrı ön kayıtla test edilir.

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

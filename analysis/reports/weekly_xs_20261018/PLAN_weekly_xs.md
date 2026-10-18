# Haftalık kesitsel mekanizmalar: funding carry ve kaldıraç birikimi — ön kayıt (2026-10-18, sonuçlardan önce)

Kullanıcı: "Haftalıkta başka şeyler de çalışabilir." Daha önce denenenler (tekrarlanmıyor): 14 günlük kesitsel momentum, çiftler / haftalık dönüş,
spot-perp carry, baz, kesitsel göreli kalabalık, hikâyeler (günlük/haftalık 0/8). Araç `tools/weekly_xs.py`.
Evren: BTC, ETH, SOL + "ciddi" 20 altcoin (XRP SUI BNB ADA ZEC ENA LINK AVAX LTC WLD AAVE BCH TAO NEAR FIL UNI DOT ONDO ARB TIA); bir coin en az 60 günlük
geçmişi olunca evrene girer. Uyarı: altcoin listesi bugünkü büyüklüğe göre seçildi (hayatta kalan yanlılığı); long-short yapı bunu azaltır, sıfırlamaz.

## Kurallar (her pazartesi 00:00 UTC, 7 gün tutma, dolar-nötr: long 0.5 / short 0.5 eşit ağırlık, en alt ve en üst üçte birlik dilimler)
- X1 kesitsel funding carry: skor = son 7 günde ödenen funding toplamı. En düşük üçte bir LONG (short'lar ödüyor / kalabalık short), en yüksek üçte bir SHORT
  (long'lar ödüyor). Mekanizma: kalabalık taraf hem funding öder hem de sonraki hafta geride kalır. Getiri fiyat + funding olarak ayrıştırılıp raporlanır.
- X2 kesitsel kaldıraç birikimi: skor = açık pozisyonun (kontrat adedi) 7 günlük log değişimi. En çok artan üçte bir SHORT (kaldıraç yığılması → zorunlu
  çözülme riski), en çok azalan üçte bir LONG (kaldıraç temizlenmiş).
Maliyet: gerçek ücret tablosu (`analysis/reports/real_cost_20261018`): taker 5 bps + altcoin spread payı → 7 bps/taraf, yeniden dengelemede değişen
ağırlık kadar. Funding gerçek.

## Kabul
Seçim 2022-03 → 2025-10 (yarılar 2024-01), son 11 ay 2025-11 → 2026-10-14. Haftalık Sharpe (×√52) seçimde ≥ 0.7, iki yarı > 0, son 11 ay > 0;
permütasyon şans testi (her hafta skorlar coin'ler arasında karıştırılır, 500) p ≤ 0.05; 2 test üzerinde Holm ≤ 0.10.
Ayrıca: CROWD + K2C4 ile haftalık korelasyon ve eşit riskli eklemede portföy Sharpe'ı (bilgi).

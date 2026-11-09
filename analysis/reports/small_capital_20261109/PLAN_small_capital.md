# Plan — 200 $ ile CROWD: stop ve evren (2026-11-09, sonuçlardan önce yazıldı)

Soru: 200 $ sermayede, bugünkü Binance lot sınırlarıyla (tek lot / en az işlem: BTC 74.17 / 50, ETH 2.10 / 20, SOL 0.86 / 5 $) canlı yürütücünün kuralları
(en yakın lota yuvarlama; en az işlemin altı veya hedefin 2 katını aşan boy = işlem yok) altında hangi ayar kullanılmalı?

Dönem 2022-03 → 2026-10-14, maliyet REAL_USDT_BNB, limit emir modeli (research_core ile aynı). Boyutlandırmada 200 $ sabit (bileşik yok).

Sabit ayarlar (12): bacak F1 (|z24| ≥ 0.75) / A (0.5) × stop yok / 4σ (yürütücüdeki) / 6σ × evren BTC+ETH+SOL / ETH+SOL.
Stop: karar kapanışından ±kσ, σ = son 60 günlük kapanış getirisi std'si (`crowd_live.sigma`); 5m barlarla son fiyat, dolum tetik ya da daha kötü açılış,
taker 5 bps, tetik barının kapanışındaki funding sayılmaz, ertesi karara kadar düz. Sınır: yürütücü mark fiyat kullanır, burada son fiyat.

Karar kuralı:
- Varsayılan: F1, 4σ, üç coin. Kontrol: stopsuz üç coin ayarı, önceki lot simülasyonuyla aynı Sharpe'ı (1.82) vermeli.
- Başka bir ayar ancak varsayılana göre eşli blok bootstrap P(kazanç ≤ 0) ≤ 0.10 ve seçim / test dönemlerinde kazanç ≥ 0 ise tercih edilir. En iyi Sharpe'lı ayar sırf en iyi diye seçilmez.
- Felaket stopu kazanç için değil kesinti sigortası için: maliyeti Sharpe'ta ≤ 0.10 ise kalır.
- Görülmüş veri: sonuç en fazla paper / kuru hesap ayarı olur.

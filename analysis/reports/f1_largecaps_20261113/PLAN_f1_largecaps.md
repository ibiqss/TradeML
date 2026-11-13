# Plan — F1 büyük coinlerde (2026-11-13; sonuçlardan önce yazıldı)

**Soru.** F1 kuralı (kalabalık oranı z24, eşik 0.75, 200 günlük ortalama yarı boyut kuralı, 24 saat) BTC / ETH / SOL dışındaki büyük coinlerde kendi verisiyle çalışıyor mu; üçlüye eklemek portföyü iyileştiriyor mu?

**Görülen.** Ekim'de eski eşikle (0.5) 13 ve 20 coinlik evrenler denendi (`ideas/crowd_multicoin_20261015`, `crowd_risk_20261015/RESULTS_serious20.md`): az sayıda coin seçim döneminde geçti, son 11 ayda bozuldu; coin seçimi kalıcı değildi; BTC sinyaliyle alt işlemi BTC işleminin kaldıraçlı kopyasıydı. Eşik 0.75 bu coinlerde hiç denenmedi. Son 11 ay bağımsız değildir.

**Evren (sonuca göre değil, büyüklüğe göre sabit).** Laboratuvar verisinde 2022'den beri bulunan büyük coinler: **BNB, XRP, DOGE, ADA, TRX, LINK, AVAX, BCH, LTC** (9 coin). SUI, TON, HYPE gibi daha yeni büyük coinler aynı uzunlukta veriye sahip olmadığı için kapsam dışı. Yalnız coin'in kendi sinyali; BTC sinyaliyle işlem denenmez.

## Yöntem
- Hedef: `research_core.crowd_targets(coin, 0.75)`. Defter: `crowd_economics.coin_book`, **taker** maliyet (altlarda maker dolum pencereleri yok), REAL_USDT_BNB, funding dahil. Dönemler `research_core.PERIODS` (seçim 2022-03 → 2025-10, half1, half2, test = son 11 ay).
- Karşılaştırma tabanı: BTC / ETH / SOL aynı yöntemle (taker), eşit ağırlık 1/3.
- Portföy testi: üçlü + aday coin, dört coine eşit ağırlık 1/4; üçlünün seçim dönemi oynaklığına ölçeklenir.

## Karar (önceden sabit) — coin "paper adayı" sayılır, hepsi birden:
1. Seçim dönemi Sharpe ≥ 0.7.
2. half1, half2, test toplam getirileri ≥ 0.
3. Ay bloklu bootstrap ile P(günlük ortalama ≤ 0) ≤ 0.10 ve dokuz coinin ailesinde BH q ≤ 0.20.
4. Üçlüye eklenince Sharpe hem seçimde hem testte üçlününkinden düşük değil.

Aksi RED. Geçen coin Ocak başlangıcına girmez; ayrı paper bacağı önerilir, sunucu değişikliği kullanıcı onayı ister. Dokuz deneme deneme defterine yazılır. Coin başına yıllık Sharpe, en kötü düşüş, işlem sayısı ve üçlüyle korelasyon ayrıca raporlanır.

Araç `tools/f1_largecaps.py`, testler `tests/test_f1_largecaps.py`.

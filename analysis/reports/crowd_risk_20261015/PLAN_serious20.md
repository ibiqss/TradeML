# "Ciddi 20 altcoin" evreninde CROWD ve temiz yaygınlık — ön kayıt (2026-10-16, sonuçlardan önce)

Evren (`data/snapshots/universe_serious_20261016b`, veri `xcoinsS_20261016`): XRP SUI BNB ADA ZEC ENA LINK AVAX LTC WLD AAVE BCH TAO NEAR
FIL UNI DOT ONDO ARB TIA. Araç `tools/crowd_serious20.py`. Çekirdek M = P3 BTC/ETH/SOL CROWD_MA200, limit emir (`crowd_stack_robust.Lab`).
Altcoinlerde 5m verisi yok → maker modeli yok, taker 10 bps/taraf + gerçek funding (muhafazakâr). Seçim 2022-03 → 2025-10 (geç listelenen
coinlerde ilk geçerli kalabalık z'sinden), son 11 ay 2025-11 → 2026-10-14, son 3 ay ayrıca.

## 1A — altcoinlerde CROWD
Coin başına: OWN (kendi kalabalık sinyali + kendi SMA200), BTCSIG_BTCREG (BTC'nin CROWD_MA200 kararı aynen alt'a), BTCSIG (BTC yönü,
alt'ın SMA200'ü). Coin kabulü (önceki çalışmayla aynı): seçimde Sharpe ≥ 0.7, toplam > 0, 20 bps stres maliyetinde toplam > 0;
seçimde ≥ 365 gün yoksa kabul edilmez (yalnız raporlanır).
Sepet: varyant başına kabul edilen coinlerin eşit ağırlıklı kitabı (ALT_OWN, ALT_BTC = BTCSIG_BTCREG).
Birleşim: M ve sepet seçim dönemi oynaklığına göre eşit riske ölçeklenir, ağırlık çekirdek/alt = 70/30 (birincil) ve 50/50 (ikincil),
birleşik kitap M'nin seçim oynaklığına yeniden ölçeklenir.
Kabul (birincil 70/30): seçim Calmar ≥ 1.10 × M, son 11 ay Sharpe ≥ M, ve 2024-08 → 2025-04 en büyük düşüşü M'ninkinden derin değil.

## 1B — P3 üstüne temiz yaygınlık boyutu
BTC/ETH/SOL'ün her biri için: diğer 22 coinin (20 ciddi alt + diğer 2 çekirdek) kaçının z24'ü işlem yönündeki kalabalık tarafında
|z24| > 0.5 (short için > +0.5, long için < −0.5), payın 365 günlük yüzdeliği → çarpan 0.5 / 1 / 1.5 (merkez eşik 1/3–2/3).
Varyant 1B-ALT: yalnız 20 alt eş. Kabul: seçim Sharpe ≥ M seçim (1.56) VE son 11 ay Sharpe ≥ M + 0.05.

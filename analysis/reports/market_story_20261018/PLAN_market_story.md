# Piyasa hikâyeleri (anlam bağlamlı birleşim) — ön kayıt (2026-10-18, sonuçlardan önce; kullanıcı onayladı)

Tercüman `tools/market_story.py` (commit ffc3621a): 4 saatlik pencere t (t−4h, t] → eylem A_t, etiket, bağlam; OI kontrat adediyle.
Taslak: `analysis/strategy_factory/ideas/market_story_20261018/STORIES_DRAFT.md`. Araç `tools/market_story_test.py`. BTC/ETH/SOL perp.
"Önceki 48 saat" = t−12 … t−1 pencereleri, "son 24 saat" = t−5 … t. Getiri/funding karar anında bilinen değerlerle; giriş t kapanışı.

## Kesin tanımlar
- L1 sağlıklı devam: trend UP; A_t ∈ {NEW_LONGS, PASSIVE_LONGS} ve spot agresör z > 0; önceki 48 saatte ≥ 1 LONG_FLUSH; funding HOT değil → LONG 72 s.
- L2 kapitülasyon dibi: konum BOTTOM; t−6 … t−1 içinde hacim ≥ 1.5× olan ≥ 2 LONG_FLUSH; A_t = SELL_ABSORBED → LONG 72 s.
- L3 short sıkışması: önceki 48 saatte ≥ 2 {NEW_SHORTS, PASSIVE_SHORTS}; t kapanışı, son short birikimi penceresinin kapanışının altında değil;
  A_t = SHORT_COVER; t'de funding COLD veya RETAIL_SHORT → LONG 72 s.
- L4 spot'tan gerçek para: son 48 saatte (t dahil) ≥ 2 SPOT_BUY_PERP_SELL ve t'de bu etiket var; kapanış(t) ≥ kapanış(t−12); funding HOT değil → LONG 72 s.
- S1 içi boş yükseliş: trend DOWN; A_t = SHORT_COVER; önceki 48 saatte NEW_LONGS / PASSIVE_LONGS yok; kapanış(t) > kapanış(t−12);
  funding z(t) > funding z(t−12) → SHORT 72 s.
- S2 tepede dağıtım: konum TOP; son 24 saatte ≥ 2 BUY_ABSORBED (t dahil, A_t = BUY_ABSORBED); RETAIL_LONG → SHORT 72 s.
- S3 geç kalan kaldıraç: trend UP, konum TOP, funding HOT, RETAIL_LONG; A_t = NEW_LONGS ve spot agresör z < 0 → SHORT 24 s.
- S4 sağlıklı düşüş: trend DOWN; A_t ∈ {NEW_SHORTS, PASSIVE_SHORTS} ve spot agresör z < 0; önceki 48 saatte ≥ 1 SHORT_COVER; funding COLD değil → SHORT 72 s.

## Ölçüm ve kabul
İşlem: tam coin notional, taker 10 bps/taraf + gerçek funding, aynı coin ve hikâyede çakışan işlem yok (money_flow ile aynı muhasebe).
Önce yalnız seçim dönemi (2022-03 → 2025-10) açılır. Seçim kabulü (hepsi): ≥ 30 işlem; net ortalama > 0 ve gün kümeli t ≥ 2; iki yarı (2024-01) > 0;
aynı coin / aynı ay / aynı yön rastgele 4 saatlik giriş şans testi (300) p ≤ 0.05; 8 hikâye üzerinde Holm ≤ 0.10.
Son 11 ay (2025-11 → 2026-10-14) bundan sonra bir kez, sekizi için birlikte açılır; nihai kabul ayrıca son 11 ay net ortalaması > 0.
30'dan az işlemli hikâye "yetersiz örnek" olarak raporlanır (kabul edilemez).

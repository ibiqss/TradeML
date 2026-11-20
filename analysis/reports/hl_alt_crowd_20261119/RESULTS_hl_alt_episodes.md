# Hyperliquid altcoin kalabalığı — F1 tarzı bölümler (ikinci tur) — sonuç (2026-11-20)

Plan `PLAN_hl_alt_episodes.md` (commit eced8242, sonuçlardan önce; ama birinci tur sonucunu gördükten sonra yazıldı → ikinci tur).
Araç `tools/hl_alt_episodes.py` (f5bb7518), takvim düzeltmesi 2026-11-19 gece (arşiv boşluğu 2025-10-25 → 12-15; görüntü başına bir gün).
Ham: `raw/hl_alt_episodes.json`, `raw/episodes_books.csv`. Aşağıdaki sayılar **düzeltilmiş** koşudur.

**Hüküm: 4 / 4 RED.** E2 sınırda: beş koşuldan dördü sağlandı, BH q 0.202 > 0.20.

| | net Sharpe | brüt | P(≤0) | yarılar (2026-06-05) | 20 bps | BH q | ciro/gün | aktif coin | F1 ρ |
|---|---|---|---|---|---|---|---|---|---|
| E1 hesap sayısı | −0.18 | 0.50 | 0.56 | −1.06 / 0.96 | −0.86 | 0.56 | 0.34 | 14.3 | 0.03 |
| **E2 notional** | **1.74** | 2.74 | **0.051** | 2.90 / 0.64 | **0.74** | **0.202** | 0.47 | 13.3 | 0.02 |
| E3 sayı + balina karşıda | −0.02 | 0.55 | 0.50 | −1.01 / 1.16 | −0.59 | 0.56 | 0.32 | 11.1 | 0.08 |
| E4 küçük − balina | 0.16 | 0.99 | 0.43 | −0.54 / 0.94 | −0.67 | 0.56 | 0.40 | 10.5 | 0.04 |

Düzeltme öncesi E2: net 1.99, P 0.024, q 0.096 (geçiyordu) — geçişin bir kısmı boşluğu köprüleyen hatadan geliyordu.

## E2 ayrıntı (betimleyici)
- 333 gün, yıllık +29.7 %, DD −8.4 %, %90 bootstrap [−0.01, +3.37]. Aylık: 10 artı, 2 boş (arşiv boşluğu), 2 hafif eksi (2026-10 −0.7 %, 11 −0.3 %).
- Hedgesiz (yönlü) net 0.61; ortalama hedge öncesi net maruziyet −0.025; brüt kârın 0.81'i coin bacaklarından.
- Kalabalık bizim tarafa dönünce kapatma kuralı (planda yazılı değildi): kapatılmasa net 1.35, P 0.11.
- Gecikme sönümü (net): 0 → 0.16, 1 → 1.11, 2 → 1.74, 3 → 1.22. Gecikme 0'ın zayıf olması: kâr birkaç gün–coin hücresinde.
- Coin dağılımı: en çok ZEC, PUMP, XRP, CASHCAT, HYPE; en kötü ZRO, UNI. Tek coin çıkarınca brüt 2.09–2.46; en iyi 3 coin çıkınca 1.36.
  En büyük |r| değerleri gerçek olaylar (2025-10-11 çöküşü vb.), veri hatası görülmedi. En iyi 10 gün çıkınca net ~0.5: F1 gibi seyrek büyük günler.
- E1 (F1'in birebir ölçüsü, hesap sayısı) boş: altlarda bilgi "kaç kişi"de değil, "ne kadar para"da.

## F1 / G ile birleşim (sonradan, betimleyici; karar değil)
2025-12-16 → 2026-10-13, 302 gün, G ile ρ 0.06. Aynı riskte (40 % yıllık oynaklık): G Sharpe 2.17 (DD −14.2 %), G + 0.5·E2 2.64 (DD −12.1 %).
G'nin zayıf ilk yarısında (0.91) birleşim 2.21. Pratik engel: E2 ortalama ~13 coin + hedge sepeti taşır (en çok 49 coin); 20 USD canlı
sermayeyle uygulanamaz.

## Okuma
F1 ile ilişkisiz, mekanizması aynı (küçük hesap yığılmasının karşısı) bir aday; ama kanıt eşiği geçmedi ve ikinci turda bulundu.
Doğru sonraki adım kuralı bu haliyle dondurup ileri kayda (paper) almak: KABUL ancak ileri veriyle.

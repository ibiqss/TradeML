# Kapı doğruluk denetimi — ön kayıt (2026-10-14, sonuçlardan önce)

Kapsam yalnız kapı altyapısı; alpha araştırması, strateji, canlı sistem yok; dal birleştirilmez. Bütün karşılaştırmalar sentetik;
hiçbir politika görülmüş gerçek alpha sonuçlarına göre seçilmez. Araçlar: `tools/gate_audit_g1.py` (gerçek akış sayımları),
`tools/gate_budget_robustness.py` (G3 bütçe politikaları + G5 dayanıklılık), tohum 20261014.

## G1 — aday akışı (gerçek araştırma akışı, mevcut kodla)
7 entegre araç legacy ve staged modda ayrı klasörlere koşulur (geçici kayıt). Araç başına: üretilen aday, legacy'nin elediği,
staged'in tuttuğu (DISCOVERED / UNDERPOWERED / REQUIRES_VALIDATION), staged'in eleği (ECONOMICALLY_UNVIABLE), belirsizliği bilinmeyen
(UNKNOWN_UNCERTAINTY); legacy çıktı dosyasının iki modda bayt bayt aynı olup olmadığı; kayıttaki satır sayısı = üretilen aday.
Ham robust SE ile türetilmiş/naif SE karar farkları raporlanır.

## G3 — hata bütçesi politikaları (tamamen sentetik)
60 kampanyalık diziler (20 000 tekrar); kampanya başına bir teyit testi; olasılık 0.25 ile gerçek aday (tek yönlü z ~ N(1.71, 1), yani
α 0.025'te güç ≈ 0.40), aksi halde null z ~ N(0, 1). Politikalar: k⁻² (0.05·6/(π²k²)), geometrik (0.05·2⁻ᵏ), k⁻¹·⁵ (0.05/(ζ(1.5)k¹·⁵)),
yıllık sabit bütçe (yılda 6 kampanya, yıl başına 0.05 eşit bölünür), kampanya başına sabit 0.05 (global kontrol yok), LOND (çevrimiçi FDR,
γₖ = 6/(π²k²)). Ölçüler: toplam FWER (herhangi bir yanlış teyit), FDR, gerçek teyit oranı kampanya 1–10 / 11–30 / 31–60.
FWER ve FDR ayrı raporlanır; politika seçimi yalnız bu sentetik sonuçlara dayanır.

## G5 — dayanıklılık (20 aile, 1 gerçek Sharpe 1.0, null ρ 0.5, 200 kampanya; gate_final_study kayıt üreticisi)
Senaryolar: taban; rejim değişimi (sinyal yalnız seçim penceresinde, test ve ileride yok); ileride kaybolma; ileride doğrusal sönme (3 yılda 0);
ileride işaret dönmesi; coinler arası ortak sinyal (3 coin aynı özellik); null korelasyonu ρ 0.9; kalın kuyruk/oynaklık kümelenmesi stresi
(ileri blokların %20'si 2× ölçek); iid ileri bootstrap (kümelenme yok). Boru hatları aynı veride: ESKİ (ileri veri yok), ESKİ + aynı teyit 3 y,
YENİ (başarısız değil doğrulama, 2 yuva Bonferroni 3 y), YENİ O'Brien-Fleming. Ölçüler: FWER, FDR, gerçek tespit, ölü sinyalin teyit oranı,
ilk-5 sıralama tutma.

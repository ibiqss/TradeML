# Faiz rejimine göre CROWD boyutu — ön kayıt (2026-10-16, sonuçlardan önce)

Kullanıcı hipotezi: ABD faiz yönü (gevşeme / sıkılaşma) kriptoyu rejim olarak sürüklüyor. Günlük faiz değişimi testi (M4) tutarsız çıktı;
burada yavaş rejim, CROWD'un yönüne göre boyut olarak test edilir. Araç `tools/rates_regime.py`; veri FRED DGS10 ve DFII10 (D+2 bilinir).
Rejim = faizin L gözlemlik değişimi (L ∈ {60, 120}, ~3 ve ~6 ay): değişim < 0 → GEVŞEME, > 0 → SIKILAŞMA.
Kural (yön önceden sabit): GEVŞEME'de CROWD long'ları × 1.5, short'ları × 0.5; SIKILAŞMA'da long'lar × 0.5, short'lar × 1.5.
P3 limit emirli (M: seçim Sharpe 1.56, son 11 ay 1.55). 4 varyant (2 seri × 2 L). Aynı riskte karşılaştırma (yıllık oynaklık M'ye eşitlenir).
Kabul: seçim Sharpe ≥ M + 0.05 ve son 11 ay Sharpe ≥ M + 0.05 ve seçimin iki yarısında da (2022-03 → 2023-12 / 2024-01 → 2025-10) Sharpe ≥ M'nin
o yarıdaki değeri. Ayrıca dairesel kaydırma (rejim serisi 500 kez ≥ 180 gün kaydırılır) p raporlanır.

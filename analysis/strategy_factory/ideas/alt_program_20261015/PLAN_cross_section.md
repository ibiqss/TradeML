# Coinler arası göreli kalabalık (piyasa-nötr) — ön kayıt (2026-10-15, sonuçlardan önce)

Soru: kalabalığın en aşırı long olduğu coinler, en az kalabalık olanlardan sonraki gün daha mı kötü gidiyor? Yönlü değil, coinler arası bahis.
13 Ekim'de 3 coinle (SOL/ETH çifti) seçimde iyi, testte ~0 çıkmıştı; burada 16 coin (BTC/ETH/SOL + 13 altcoin, alt_program.build()).
Araç `tools/alt_cross_section.py`. Motor: günlük 00:00 karar, 24 s tutma, 10 bps/taraf, funding.

## Kurallar (her gün, z24 ve fiyatı geçerli coinler arasında; z24 = coinin kendi 90 g z'sinin 24 s ortalaması)
- XS_K3: z24'ü en yüksek 3 coin short, en düşük 3 coin long; her biri 1/6 özsermaye (brüt 1, net dolar 0).
- XS_K5: 5'er coin, her biri 1/10.
- XS_K3_BETA: XS_K3, uzun ve kısa bacaklar son 60 günün BTC betasına göre ölçeklenip net beta 0 yapılır; brüt 1'e normalize.

## Değerlendirme
P3-BASE seçim oynaklığına risk eşitli; seçim 2022-03 → 2025-10, son 11 ay, son 3 ay; iki yarı (2022-03 → 2024-06, 2024-07 → 2026-10).
P3 ile korelasyon ve P3'e göre kalan alfa (Newey-West 5).
Ölçüt: seçim Sharpe ≥ 0.8 VE iki yarıda da pozitif VE P3'e göre kalan alfa t ≥ 1.65 (seçim). Geçen kural paper'a ayrı bacak adayı.

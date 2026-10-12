# K2 ve C4 uzun tutma — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/long_hold_study.py`; girişler ve yürütme `tools/exit_policy_study.py` (36033a7f) ile aynı
(başlangıç stopu girişteki son 24h ucu, 20 bps, funding, saatlik yol). Ortak işlem kümesi: girişten sonra 168 saat verisi olan
girişler (son haftalardaki girişler düşer; tüm politikalar aynı kümede). Uzun tutmada aynı coinde pozisyonlar çakışabilir (ölçüm işlem başı).

## Politikalar (7)
FIXED 72 / 120 / 168 saat; MECHANISM (OI 24h z ≤ −1.5) en çok 120 / 168 saat; TARGET_R 3 en çok 168 saat; TRAIL 24 en çok 168 saat.

## Seçim ve test
Playbook başına eğitimde (2022-03 → 2024-07) net ortalaması en yüksek politika seçilir. GEÇTİ (hepsi):
1. Test (2024-07 → 2026-10) net > 0 ve > FIXED 72 test net.
2. Bağlam null'u: test döneminde bağlamı sağlayan 4 saatlik kapanışlardan (K2: TSMOM ≤ −0.5, SHORT; C4: |TSMOM| ≥ 0.5,
   yön işaret(TSMOM)) aynı politika ve stopla, test işlem sayısı kadar rastgele giriş, 2000 çekiliş (seed 20261012);
   gerçek test ortalamasına ulaşan pay ≤ 0.10. Aynı null FIXED 72 için de raporlanır.

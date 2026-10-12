# K2 ve C4 çıkış politikaları — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 36033a7f, sonuçtan önce). Araç `tools/exit_policy_study.py`; ham exit_policies.json.

## Edge ne kadar sürüyor (stopsuz yol, 120 saat)
| | işlem | MFE medyan | MAE medyan | zirve saati %25 / %50 / %75 | zirve ≤ 12h | 12–24h | 24–48h | 48–72h | 72–120h | 72h getiri / MFE (medyan) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| K2 | 68 | 660 bps | 301 bps | 19 / 70 / 95 | 18% | 13% | 7% | 15% | 47% | 0.22 |
| C4 | 66 | 650 bps | 334 bps | 24 / 73 / 92 | 20% | 6% | 12% | 12% | 50% | 0.26 |
Süre tek değil: işlemlerin ~1/5'i ilk 12 saatte zirve yapıyor, ~yarısı 72 saatten sonra. 72. saatte medyan işlem en iyi noktasının ~%75'ini geri vermiş.

## Politikalar (net bps; eğitim → test)
- K2: seçilen MECHANISM −1.5 (OI 24h z ≤ −1.5 olunca çık): eğitim +381 → test **+213** (72h: +259 → +195), ort. süre 39 saat (72h: 50) → **GEÇTİ**.
- C4: seçilen MECHANISM −1.5: eğitim +156 → test +125 (72h: +116 → +191) → kaldı. Testte en iyi TARGET_R 3 (+220) ama eğitimde seçilmedi.
- Kısa sabit çıkışlar (12/24h) ve dar iz süren stop (6/12h) iki playbook'ta da kazancı kesiyor: kazananlar uzun koşuyor.

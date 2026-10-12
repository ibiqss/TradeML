# K2 ve C4 uzun tutma — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit d13dad93, sonuçtan önce). Araç `tools/long_hold_study.py`; ham long_hold.json.

| politika | K2 eğitim → test (n 33 / 35) | C4 eğitim → test (n 33 / 33) |
|---|---|---|
| FIXED 72 | +259 → +195 | +116 → +191 |
| FIXED 120 | +389 → +200 | +193 → +157 |
| **FIXED 168** | **+549 → +275** | +259 → +182 |
| MECHANISM ≤120 | +411 → +206 | +180 → +104 |
| MECHANISM ≤168 | +387 → +256 | +192 → +140 |
| TARGET 3R ≤168 | +248 → +151 | +103 → +209 |
| TRAIL 24 ≤168 | +294 → +173 | +157 → +57 |

- Seçilen (eğitim en iyisi) iki playbook'ta da FIXED 168. **K2 GEÇTİ** (test +275 > 72h +195; bağlam null payı 0.0035).
  **C4 kaldı** (test +182 < 72h +191; bağlam null payı 0.045).
- Aynı trend bağlamında rastgele girişler testte ~0 bps (K2 bağlamı 72h −8.7 / 168h −5.6; C4 72h +2.3 / 168h +0.7):
  uzun tutmanın getirisi trend priminden değil, giriş zamanlamasından.
- Uyarı: işlem sayısı küçük (33–35); 72 ile 168 saat arasındaki farklar gürültü bandında. K2 168h kazanma oranı %43 (az sayıda büyük kazanç).

# Katmanlı playbook'lar — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 4334df38, sonuçtan önce). Araç `tools/playbook_study.py`; ham playbooks.json.
**Geçen: 0 / 8.**

| playbook | işlem | net bps | medyan | t | q | kazanma | PF | H1 (n: bps) | H2 (n: bps) | 4h gecikmeli |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| K1 trend flush reclaim | 89 | 3 | -146 | 0.06 | 0.95 | 40% | 1.02 | 37: 20 | 52: -9 | 0 |
| K2 düşüşte rahatlama fade | 37 | 59 | -163 | 0.61 | 0.72 | 41% | 1.32 | 22: -47 | 15: 213 | 27 |
| K3 yüksek vol kapitülasyon | 18 | 277 | 228 | 1.44 | 0.40 | 78% | 4.07 | 8: -82 | 10: 565 | 188 |
| K4 spot öncülüğünde kırılım | 85 | 114 | -48 | 1.22 | 0.44 | 45% | 1.64 | 37: 179 | 48: 64 | 72 |
| K5 kaldıraçlı sahte kırılım | 4 | 146 | 63 | 0.77 | 0.71 | 50% | 3.09 | 2: 6 | 2: 287 | 113 |
| K6 sahte kırılım aşağı | 7 | 315 | 291 | 2.53 | 0.09 | 86% | 11.4 | 3: 255 | 4: 359 | 159 |
| K7 BTC öncülüğünde alt | 71 | -85 | -110 | -1.63 | 0.40 | 35% | 0.60 | 46: -119 | 25: -21 | -24 |
| K8 short squeeze ateşlemesi | 11 | -8 | -102 | -0.09 | 0.95 | 45% | 0.93 | 4: -42 | 7: 11 | -44 |

- Katman eklendikçe olay sayısı çöküyor: K5 4, K6 7, K8 11, K3 18 işlem (4.5 yıl, 3 coin). K6 q 0.09 ama 7 işlemle yarı başına 15 şartı tutmuyor.
- En dengeli aday K4 (spot öncülüğünde kırılım): 85 işlem, iki yarıda pozitif, gecikme getiriyi düşürüyor (114 → 72), ama t 1.22.
- Yön/zamanlama izi olanlar: K4, K6, K3, K8 (gecikme kötüleştiriyor). K7 net negatif: BTC'nin arkasından gelen alt yetişmesi yok.

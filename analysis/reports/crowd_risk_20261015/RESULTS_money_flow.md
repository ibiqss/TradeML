# Para giriş / çıkış zamanlaması — sonuç (2026-10-18)

Plan: `PLAN_money_flow.md` (commit 79bf5e46). JSON: `money_flow/money_flow.json`. İşlem başı net (taker + funding), tam coin notional.

## 0 / 24 kabul
| kural | bağlam | tutma | işlem (seçim) | seçim bps (t) | yarılar | test bps (n) | şans p |
|---|---|---|---|---|---|---|---|
| IN_LONG | MACRO | 72 s | 107 (89) | **+232 (2.12)** | +162 / +260 | +304 (18) | 0.247 |
| IN_LONG | TREND | 72 s | 119 (98) | +184 (1.71) | +73 / +270 | +260 (21) | 0.647 |
| IN_LONG | BASE | 72 s | 158 (128) | +128 (1.10) | +21 / +216 | +121 (30) | 0.60 |
| IN_LONG | BASE / MACRO / TREND | 24 s | 133–187 | +45…+62 (0.6–1.0) | | +26…+105 | 0.44–0.49 |
| OUT_FLUSH (tasfiye sonrası ters) | BASE | 24 s | 308 (264) | +52 (0.88) | +102 / +3 | +58 (44) | 0.02 |
| OUT_FLUSH | diğerleri | | 94–265 | +12…+147 (≤ 1.35) | | | 0.11–0.71 |
| SPOT_LED | tümü | | 132–272 | −82…+101 (≤ 1.06) | | | 0.55–0.97 |
| IN_SHORT | tümü | | < 10 işlem | — | | | — |

## Okuma
- "Yeni para long'a giriyor" (hacim ≥ 2×, OI artıyor, 24 s zirve kırılıyor, vadeli ve spot alıcılar baskın) sonrasında 72 saatte işlem başı +130…+230 bps
  kazanç var ve 2023–26 her yıl pozitif (2022 negatif). Ama aynı ay içinde rastgele açılan long'lar da aynı kadar kazanıyor (şans p 0.25–0.65): kazanç
  zamanlamadan değil, yükselen aylarda long olmaktan (piyasa betası) geliyor.
- Tasfiye sonrası dönüş (OUT_FLUSH) 2022–24'te çalışıp 2024'ten sonra sönmüş (ikinci yarı +3 bps).
- Spot öncülüğü bilgi taşımıyor; "yeni para short'a giriyor" koşulları neredeyse hiç birlikte oluşmuyor.
REJECTED: bu tanımlarla para giriş/çıkış anları, aynı dönemdeki rastgele girişlere göre zamanlama avantajı vermiyor.

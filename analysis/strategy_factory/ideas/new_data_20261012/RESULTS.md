# Yeni veri — sonuçlar (2026-10-12)

Hipotezler: [HYPOTHESES.md](HYPOTHESES.md) (commit a0ca92fa, sonuçlardan önce). Araç:
`tools/new_data_screen.py`; tablo: [new_data_screen.md](new_data_screen.md). Keşif, kanıt değil.

## Olay taraması (stop'suz, 2022-01 → 2026-10)

- FDR'dan geçen yok. En dikkat çekici: **N3 stablecoin likiditesi**: arz hızla artınca LONG
  +184 bps excess (t 1.68), arz daralınca SHORT +170 bps (t 1.86); iki yarıda da aynı işaret,
  rastgele zamanlama null'u p ≈ 0.004; q 0.52 (üç coin aynı gün sinyal → az bağımsız olay).
- Coinbase primi, DVOL/IV, ETF akışı, borsalar arası OI/funding: anlamlı bir şey yok;
  ETF olayları 7–23 adet (çok az).
- N6: DVOL filtresi yalnız-long trendi bozuyor (Sharpe 1.11 → 0.48).

## Bizim motorda (P1 profili + ölçüm ayarı, 2 000 USDT pozisyon, 5m stop, gerçek funding)

| Küme | Stop | A (2023-09 → 2026-10) | B (2022-01 → 2023-08, mark vekili) |
|---|---|---|---|
| N3a giriş → LONG | %2 (önceden tanımlı profil) | 141 işlem, +32 bps, t 0.46; işlemlerin %74'ü stop | +29 bps, t 0.18 |
| N3b çıkış → SHORT | %2 | +32 bps, t 0.49 | +108 bps, t 0.93 |
| N3a giriş → LONG | **%8 (sonuç görüldükten sonra seçildi)** | 138 işlem, +172 bps, t 1.57, PF 1.64, DD %13.7 | +225 bps, t 0.98 (39 işlem) |
| N3b çıkış → SHORT | %8 (sonradan) | +27 bps, t 0.28, DD %31.6 | +144 bps, t 0.97 |

N3a LONG (%8 stop) günlük PnL: Sharpe 1.02, piyasa korelasyonu 0.48, TREND_LIQ ile 0.45;
50/50 karışım Sharpe 1.16. LONG kârı 2023'e yığılı (+657 bps/işlem; 2025 −57, 2022 −803).

Sonuç: yeni veriden kanıtlanmış bir kenar çıkmadı. Stablecoin likiditesi bir rejim/beta
sinyali gibi davranıyor ve trendle kısmen örtüşüyor; doğrulaması yalnız kayıt sonrası
gelecek veride (forward) yapılabilir.

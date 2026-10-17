# ABD piyasası bağımsız edge taraması — sonuç (2026-10-17)

Plan: `PLAN_us_screen.md` (commit fb684871). JSON: `us_edge_screen.json`, `us_overnight_posthoc.json`.

## Hata ve düzeltme
İlk koşuda OVERNIGHT ailesi KABUL çıktı (IWM test alfa %8.4, t 1.90). Kontrolde kıyas penceresinin yanlış olduğu görüldü: gece getirisi
(kapanış t → açılış t+1) açılıştan açılışa SPY getirisiyle kıyaslanmış, beta yapay ~0, alfa şişmiş. Kıyas kapanış t → kapanış t+1'e
hizalandı (commit sonrası koşu); yalnız bu aile etkilendi. Aşağıdaki sayılar düzeltilmiş koşudan.

## Sonuç — 0 / 11 kabul (seçim 2000–2015, hiç bakılmamış test 2016-01 → 2026-10)
| aile | seçilen hücre | seçim alfa (t) / Sharpe / beta | seçimden geçti | test alfa (t) / Sharpe / DD | test SPY Sharpe |
|---|---|---|---|---|---|
| BOND_EQ (SPY↔TLT momentum) | L6 | %9.1 (2.53) / 0.69 / 0.06 | evet | −%2.1 (−0.57) / 0.37 / −34 | 0.75 |
| MR_RSI2 (trend içinde düşüş al) | r10 | %3.6 (2.94) / 0.67 / 0.09 | evet | +%1.3 (0.75) / 0.52 / −13 | 0.75 |
| OVERNIGHT (kapanışta al, açılışta sat) | IWM | %4.0 (1.65) / 0.44 / 0.33 | hayır | +%1.6 (0.46) / 0.56 / −29 | 0.75 |
| TSMOM (6 varlık, %10 vol) | AVG | %2.3 (1.73) / 0.42 / −0.03 | hayır | +%1.6 (1.05) / 0.38 / −9 | 0.75 |
| TOM (ay dönümü) | K4 | %3.6 (1.72) / 0.45 / 0.29 | hayır | +%1.0 (0.44) / 0.55 / −17 | 0.75 |
| SECTOR_MOM | L12 | %2.5 (1.20) / 0.31 / 0.83 | hayır | +%1.6 (0.65) / 0.77 / −28 | 0.75 |
| VOL_MANAGED | t20 | %1.4 (0.67) / 0.26 / 0.90 | hayır | +%3.2 (1.12) / 0.87 / −27 | 0.75 |
| TREND_SPY (SMA) | N200 | %1.4 (0.63) / 0.25 / 0.30 | hayır | +%2.7 (1.01) / 0.78 / −20 | 0.75 |
| VIX_CARRY (SVXY contango) | x0.90 | %9.7 (0.60) / 0.82 / 1.36 | hayır (ızgara %33) | +%5.8 (0.73) / 0.49 / −44 | 0.75 |
| CREDIT (HYG/LQD) | N100 | %1.9 (1.06) / 0.33 / 0.14 | hayır | −%3.6 (−1.28) / 0.25 / −36 | 0.75 |
| PUTCALL (korkuyu al) | z1.0 H5 | %2.0 (1.06) / 0.30 / 0.30 | hayır | −%2.9 (−1.04) / 0.30 / −28 | 0.75 |

Gece etkisi (post-hoc): taraf başı her +1 bps maliyet yıllık ~%5 siler; IWM test brüt %13 → 2 bps'te %2.9. Küçük sermayede emir başı asgari
komisyon (0.35 $ × 2) 300 $ için yılda ~%59, 1 000 $ için ~%18 maliyet → bizim ölçekte uygulanamaz.

## Hüküm
Bağımsız alfa bulunamadı. Seçimden geçen iki aile (SPY↔TLT momentum, RSI(2) dönüşü) testte tutmadı ya da çok zayıf kaldı. Trend, oynaklık
yönetimi ve TSMOM testte al-tut'a yakın Sharpe'ı daha düşük düşüşle veriyor — bunlar alfa değil, risk yönetimi faydası.

# Birleşik bağlam — sonuçlar (2026-10-12, keşif)

A: 0/16 geçti; en iyi S8 sıkışmadan akışlı kırılım 72h (40 olay, +232 bps net, t 2.16, q 0.25, iki yarıda pozitif). Ham: combo_context_A.json.

## B — LightGBM walk-forward (2023-01 → 2026-10): 0 / 2 geçti

- B24: alpha t -0.01 (null maks -0.34), Sharpe -0.08, maks DD -45.32%, aylık IC 0.0345 (t 2.07); yarılar {'B_H1': {'alpha_annual_pct': -12.73, 'alpha_t': -0.59, 'sharpe': -0.45}, 'B_H2': {'alpha_annual_pct': 8.75, 'alpha_t': 0.4, 'sharpe': 0.24}}; en çok kazanç: ['stable_30d', 'stable_7d', 'cb_premium_z', 'dvol_minus_rv30', 'volume_z', 'btc_ret_7d']; en güçlü etkileşimler: [('stable_7d', 'stable_30d'), ('dist_hi20', 'stable_30d'), ('volume_z', 'cb_premium_z'), ('cb_premium_z', 'btc_tsmom')]
- B72: alpha t 0.61 (null maks 0.29), Sharpe 0.3, maks DD -39.7%, aylık IC 0.0214 (t 0.8); yarılar {'B_H1': {'alpha_annual_pct': -21.76, 'alpha_t': -1.13, 'sharpe': -0.69}, 'B_H2': {'alpha_annual_pct': 35.36, 'alpha_t': 1.53, 'sharpe': 1.14}}; en çok kazanç: ['stable_30d', 'dvol_minus_rv30', 'funding_7d', 'toptrader_z', 'cb_premium_z', 'stable_7d']; en güçlü etkileşimler: [('cb_premium_z', 'stable_30d'), ('dist_hi20', 'stable_30d'), ('stable_7d', 'stable_30d'), ('funding_7d', 'stable_30d')]
- B24'te aylık IC t 2.07 (sıralama bilgisi var gibi) ama önceden sabit işlem kuralı kâra çeviremedi; kural sonradan değiştirilmedi.

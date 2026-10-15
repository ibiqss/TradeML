# Kalabalık yaygınlığı için altcoin gerekli mi — sonuç (2026-10-15)

Plan: `PLAN_breadth_peers.md` (commit 5d52c00f). JSON: `breadth_peers/crowd_breadth_peers.json`. P3 BTC/ETH/SOL, maker, Sharpe.

| tasarım | tüm | seçim 2022-03→2025-10 | son 11 ay | 2023+ |
|---|---|---|---|---|
| M (maker) | 1.56 | 1.56 | 1.55 | 1.56 |
| M+BR16 | 1.61 | 1.47 | 2.16 | 1.80 |
| M+BR3 | 1.49 | 1.42 | 1.71 | 1.63 |
| M+DVT | 1.71 | 1.53 | 2.32 | 1.73 |
| M+BR16+DVT | 1.78 | 1.55 | 2.57 | 1.84 |
| M+BR3+DVT | 1.72 | 1.49 | 2.47 | 1.81 |

Ön kayıtlı karar: BR3, BR16'nın yerine geçemez (seçim döneminde BR16'nın kendisi bile kazanç vermiyor: −0.09, BR3 −0.14).

Yorum: yaygınlık çarpanının katkısı ağırlıkla son 11 aydan geliyor; 2022-03 → 2025-10 seçim döneminde Sharpe'ı düşürüyor. 3 coinlik tanım
daha da zayıf. Altcoin verisinin sunucuya getireceği karmaşıklığa değecek sağlam bir kanıt yok; paper/canlı bacaklarından yaygınlık çıkarılır,
yalnız BTC/ETH/SOL verisi kullanılır. Bu, önceki "A = maker + yaygınlık" önerisinin geri alınmasıdır.

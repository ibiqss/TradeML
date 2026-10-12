# Sunucu verisi incelemesi (2026-10-12, salt-okuma kopya)

Kaynak: Oracle shadow sunucusu (129.159.25.138). Çalışanlar: `tradebot-reference-worker` (3 dondurulmuş strateji ham paper gözlemi),
`tradebot-reference-collector` (açık piyasa verisi), notifier, dashboard. Likidasyon toplayıcı servis ÇALIŞMIYOR (forceOrder arşivi yok).
Kopyalar: `analysis/input/server_runtime_lean_20261012.sqlite3(.gz)` (mum girdi kopyaları hariç; sha256 gz 1d9b5f10…),
`analysis/input/server_market_20261012.sqlite3(.gz)` (sha256 gz bad8bcb3…; 2026-09-08 → 2026-10-12: 1h/5m mum, saatlik büyük işlem akışı,
funding, OI ve yüksek frekanslı OI). Araç `tools/server_shadow_review.py`; ham shadow_review.json.

## 3 referans stratejinin forward paper sonucu (2026-09-10 → 2026-10-12, işlem başı 100 USDT, maliyet dahil)
| aday | işlem | net bps/işlem | kazanma | net USDT |
|---|---:|---:|---:|---:|
| LONG_FROZEN_CORE_69K | 13 | −91 | 38% | −11.9 |
| SHORT_CAUSAL_RANKER_SIDEWAYS_H96 | 6 | −338 | 33% | −20.3 |
| SHORT_CAUSAL_RANKER_TRANSITION_H96 | 11 | −397 | 18% | −43.7 |
Toplam 30 işlem −75.8 USDT (−253 bps/işlem): emekliye ayırma kararı (2026-10-02) forward'da da doğrulanıyor.

## Yürütme farkı (gözlenen kotasyon dolumu vs backtest'in kullandığı 1h açılış)
Giriş kayması ort. +0.7 bps (medyan 0.0, std 3.2), çıkış −0.7 bps (std 6.1); karar → dolum gecikmesi medyan 12.8 sn.
Motorun 5 bps/taraf kayma varsayımı bu ölçekte (100 USDT, piyasa etkisi yok) muhafazakâr; gerçek kayma ~1 bps ± 3–6.

## Likidasyon haritası doğrulaması (yerel COIN-M gerçek likidasyonları, 2023-06 → 2024-10)
`tools/liq_map_validation.py`: modellenen long/short likidasyonları ile gerçek COIN-M likidasyonları günlük Spearman 0.70–0.81,
saatlik 0.46–0.84; modelin en yoğun %1 saatlerinin %55–76'sı gerçek en yoğun %5 içinde (BTC/ETH). Harita gerçekçi.

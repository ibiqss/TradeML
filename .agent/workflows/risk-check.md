---
description: Mevcut parametrelerin risk profilini kontrol et. GA gate kriterleri, position sizing, BotConfig limitleri.
---

# /risk-check — Risk Analizi Workflow

Aktif stratejinin ve bot config'inin risk profilini değerlendirir.

## Ne Zaman Kullanılır
- Live trading'e geçmeden önce
- Yeni GA combo bulduktan sonra
- `BotConfig` değişikliği sonrası
- Beklenmedik büyük kayıptan sonra

## Adımlar

### 1. BotConfig Risk Parametrelerini Yükle
`live_trading/core/config.py` → `BotConfig` dataclass:
```python
from live_trading.core.config import BotConfig
cfg = BotConfig()
# Kontrol et:
# cfg.risk_per_trade         (önerilen: 0.01-0.05)
# cfg.max_drawdown_pct       (live durma eşiği)
# cfg.loss_streak_trades     (üst üste kayıp limiti)
# cfg.leverage               (önerilen: ≤10x)
# cfg.sl_atr_mult, tp_atr_mult
```

### 2. GA Gate Kriterlerini Kontrol Et
`indicator_discoverer.py` gate kriterleri:
```
gate_min_sharpe:       1.2   → Sharpe < 1.2 → FAIL
gate_max_drawdown:    12.0   → MaxDD > 12% → FAIL
gate_min_profit_factor: 1.25 → PF < 1.25 → FAIL
gate_min_trades:        80   → Trades < 80 → FAIL
gate_min_pass_rate:    0.60  → Pencerelerin %60'ı kârlı olmalı
```

### 3. Aktif Strateji Metrikleri
`analysis/strategy_active.json` veya son backtest sonucunu oku:
```python
import json
active = json.load(open("analysis/strategy_active.json"))
print("Sharpe:", active.get("sharpe_ratio"))
print("MaxDD:", active.get("max_drawdown"))
print("PF:", active.get("profit_factor"))
print("Sortino:", active.get("sortino_ratio"))
print("Calmar:", active.get("calmar_ratio"))
```

### 4. Risk Raporu
```
🔍 Risk Analizi Raporu
=======================
✅/❌ Sharpe ≥ 1.2
✅/❌ Max Drawdown ≤ 12%
✅/❌ Profit Factor ≥ 1.25
✅/❌ Trade sayısı ≥ 80
✅/❌ Risk per trade ≤ 5%
✅/❌ Leverage ≤ 10x
✅/❌ BotConfig loss streak limiti tanımlı

Genel Risk: DÜŞÜK / ORTA / YÜKSEK
```

### 5. Kritik Durdurucu Kurallar
- ❌ Sharpe < 1.0 → live trading YAPMA
- ❌ MaxDD > 20% → live trading YAPMA
- ❌ `risk_per_trade > 0.10` → position sizing kontrolden çıkmış
- ⚠️ `loss_streak_trades` tanımsızsa → bot durma mekanizması yok

## Dosya Referansları
- Config: `live_trading/core/config.py` → `BotConfig`
- Aktif strateji: `analysis/strategy_active.json`
- GA gate: `ml/indicator_discoverer.py` → `IndicatorDiscoverer.__init__` parametreleri

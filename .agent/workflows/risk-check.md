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
# cfg.max_total_drawdown     (ATH'den max düşüş, önerilen: ≤0.10)
# cfg.daily_loss_limit       (günlük kayıp limiti)
# cfg.weekly_loss_limit      (haftalık kayıp limiti)
# cfg.loss_streak_trades     (üst üste kayıp limiti)
# cfg.leverage               (önerilen: ≤10x)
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

### 3. Position Sizing Doğrulama
```python
# Live bot formülü (backtest ile AYNI):
size = risk_amount / sl_distance    # leverage bölmesi YOK!
risk_amount = balance * risk_per_trade
sl_distance = abs(entry - SL)

# Maximum notional cap:
max_notional = balance * leverage * 0.50
max_size = max_notional / entry
final_size = min(size, max_size)
```

### 4. Aktif Strateji Metrikleri
```python
import json
active = json.load(open("analysis/strategy_active.json"))
combo = active.get("combo", {})
print("SL ATR mult:", combo.get("hard_stop_loss_atr"))
print("TP ATR mult:", combo.get("tp_atr_mult"))
print("Trail activation:", combo.get("trailing_activation_atr"))
print("Trail step:", combo.get("trailing_step_atr"))
```

### 5. Risk Raporu
```
🔍 Risk Analizi Raporu
=======================
✅/❌ Risk per trade ≤ 5%
✅/❌ Leverage ≤ 10x
✅/❌ Max total drawdown ≤ 10%
✅/❌ Daily loss limit tanımlı
✅/❌ Weekly loss limit tanımlı
✅/❌ Loss streak limiti tanımlı
✅/❌ Position sizing formülü doğru (leverage bölme YOK)

Genel Risk: DÜŞÜK / ORTA / YÜKSEK
```

### 6. Kritik Durdurucu Kurallar
- ❌ Sharpe < 1.0 → live trading YAPMA
- ❌ MaxDD > 20% → live trading YAPMA
- ❌ `risk_per_trade > 0.10` → position sizing kontrolden çıkmış
- ⚠️ `loss_streak_trades` tanımsızsa → bot durma mekanizması yok

## Dosya Referansları
- Config: `live_trading/core/config.py` → `BotConfig`
- Aktif strateji: `analysis/strategy_active.json`
- GA gate: `ml/indicator_discoverer.py` → `IndicatorDiscoverer.__init__` parametreleri
- Position sizing: `live_trading/core/risk_engine.py` → `calculate_position_size()`

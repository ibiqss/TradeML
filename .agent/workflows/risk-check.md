---
description: Mevcut parametrelerin risk profilini kontrol et. GA gate kriterleri, position sizing, BotConfig limitleri.
---

# /risk-check — Risk Analizi Workflow

Aktif stratejinin ve bot config'inin risk profilini değerlendirir. **Gerçek para konmadan önce her zaman çalıştır.**

---

## Ne Zaman Kullanılır
- Live trading başlatmadan önce
- Yeni GA combo veya Optuna sonucu aktifleştirildiğinde
- `BotConfig` değişikliği sonrası
- Beklenmedik büyük kayıptan sonra
- Her haftanın başında periyodik kontrol olarak

---

## Adım 1: BotConfig Risk Parametreleri

```python
from live_trading.core.config import BotConfig
cfg = BotConfig()

limits = {
    "risk_per_trade":     (cfg.risk_per_trade,     "<= 0.05",  cfg.risk_per_trade <= 0.05),
    "leverage":           (cfg.leverage,            "<= 10",    cfg.leverage <= 10),
    "max_total_drawdown": (cfg.max_total_drawdown,  "<= 0.10",  cfg.max_total_drawdown <= 0.10),
    "daily_loss_limit":   (cfg.daily_loss_limit,    "<= 0.07",  cfg.daily_loss_limit <= 0.07),
    "weekly_loss_limit":  (cfg.weekly_loss_limit,   "<= 0.12",  cfg.weekly_loss_limit <= 0.12),
    "ml_shadow_mode":     (cfg.ml_shadow_mode,      "= False",  not cfg.ml_shadow_mode),
    "candle_fetch_limit": (cfg.candle_fetch_limit,  ">= 2000",  cfg.candle_fetch_limit >= 2000),
}

for name, (val, rule, ok) in limits.items():
    print(f"{'OK' if ok else 'FAIL'} {name} = {val} (rule: {rule})")
```

❌ Herhangi FAIL → kodu düzelt, deploy yapma.

---

## Adım 2: Position Sizing Doğrulama

Formül backtest ile AYNI olmalı:

```python
# Doğru formül (leverage bölmesi YOK):
size = risk_amount / sl_distance
risk_amount = balance * risk_per_trade
sl_distance = abs(entry_price - stop_loss_price)
notional = size * entry_price

# Yanlış (backtest sapması yaratır):
# size = (risk_amount / sl_distance) / leverage  ← YAPMA
```

Kontrol: `live_trading/core/risk_engine.py` → `calculate_position_size()` metodunu oku.

---

## Adım 3: Aktif Strateji Risk Profili

```python
import json
d = json.load(open("analysis/strategy_active.json"))

# Strateji tarihi — ne zaman optimize edildi?
print("Timestamp:", d.get("timestamp", "bilinmiyor"))

combo = d.get("combo", {})
print("SL ATR mult:     ", combo.get("hard_stop_loss_atr"))
print("TP ATR mult:     ", combo.get("tp_atr_mult"))
print("Trail activation:", combo.get("trailing_activation_atr"))
print("Trail step:      ", combo.get("trailing_step_atr"))
print("Partial close %: ", combo.get("partial_close_pct"), "(% formu, live /100 yapar)")
print("Cooldown bars:   ", combo.get("cooldown_bars"))
print("Max bars:        ", combo.get("max_bars"))

# Backtest metrikleri
metrics = d.get("metrics", {})
print("\nBacktest Metrikleri:")
print("Sharpe:", metrics.get("sharpe"))
print("MaxDD: ", metrics.get("max_drawdown"))
print("PF:    ", metrics.get("profit_factor"))
print("Trades:", metrics.get("total_trades"))
```

---

## Adım 4: GA Gate Kriterleri

| Kriter | Minimum | Sonuç |
|--------|---------|-------|
| Sharpe | ≥ 1.2 | ✅/❌ |
| Max DD | ≤ 12% | ✅/❌ |
| Profit Factor | ≥ 1.25 | ✅/❌ |
| Trade sayısı | ≥ 80 | ✅/❌ |
| Strateji yaşı | ≤ 45 gün | ✅/❌ |

❌ Sharpe < 1.0 veya MaxDD > 20% → live trading YAPMA, önce `/optimize`.

---

## Adım 5: Sunucu State Kontrolü

```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "python3 -c \"
import json
s = json.load(open('logs/runtime/bot_state.json'))
print('consecutive_losses:', s.get('consecutive_losses', 0))
print('pause_until:', s.get('pause_until', 'None'))
print('daily_pnl:', s.get('daily_pnl', 0))
print('highest_balance:', s.get('highest_balance', 0))
print('total_trades:', s.get('total_trades', 0))
\""
```

- `consecutive_losses >= 3` → bot pauselanmış olabilir
- `daily_pnl / daily_start_balance < -0.05` → daily limit yakın

---

## Adım 6: Risk Raporu

```
🔍 Risk Analizi Raporu
=======================
Tarih: [YYYY-MM-DD]

CONFIG:
✅/❌ risk_per_trade ≤ 5%
✅/❌ leverage ≤ 10x
✅/❌ max_total_drawdown ≤ 10%
✅/❌ daily_loss_limit tanımlı
✅/❌ weekly_loss_limit tanımlı
✅/❌ ml_shadow_mode = False
✅/❌ candle_fetch_limit ≥ 2000

STRATEJI:
✅/❌ Sharpe ≥ 1.2
✅/❌ MaxDD ≤ 12%
✅/❌ PF ≥ 1.25
✅/❌ Trades ≥ 80
✅/❌ Strateji ≤ 45 gün eski

SUNUCU:
✅/❌ consecutive_losses < 3
✅/❌ pause_until = null

Genel Risk Seviyesi: DÜŞÜK / ORTA / YÜKSEK
Karar: ✅ DEVAM / ❌ ENGEL VAR
```

---

## Hard Stop Kuralları (Asla İhlal Etme)
- `risk_per_trade > 0.10` → position sizing kontrolden çıkmış
- `leverage > 10` → likit risk çok yüksek
- `Sharpe < 0.8` → strateji edge kaybetmiş, trade yapma
- `MaxDD > 20%` → strateji çökmüş, trade yapma

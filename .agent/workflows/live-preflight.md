---
description: Live trading öncesi uçuş kontrol listesi. API bağlantısı, bakiye, risk limitleri, strateji doğrulama, env variables kontrolü.
---

# /live-preflight — Live Trading Öncesi Kontrol Workflow

Live bot'u başlatmadan veya yeniden deploy etmeden önce çalıştırılır. Her adım **otomatik veya yarı-otomatik** olarak agent tarafından yürütülür.

## Ne Zaman Kullanılır
- Live bot ilk kez başlatılmadan önce
- Her `/live-deploy` öncesinde **zorunlu**
- `strategy_active.json` değişikliği sonrası
- Uzun bir durdurma/restart sonrası

---

## Adım 1: Testler Geçiyor mu?

```powershell
python -m pytest tests/ -q --tb=short
```

❌ Herhangi bir test fail → deploy yapma, önce `/build-fix`.

---

## Adım 2: Environment Variables

```powershell
Get-Content .env | Select-String "API|TOKEN|SECRET"
```

Zorunlular: `BINANCE_API_KEY`, `BINANCE_API_SECRET`
Opsiyonel ama önerilen: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`

❌ Eksik key → deploy etme.

---

## Adım 3: BotConfig Güvenlik Kontrolleri

```powershell
python -c "
from live_trading.core.config import BotConfig
cfg = BotConfig()
checks = [
    ('risk_per_trade', cfg.risk_per_trade <= 0.05),
    ('leverage', cfg.leverage <= 10),
    ('max_total_drawdown', cfg.max_total_drawdown <= 0.15),
    ('ml_shadow_mode', not cfg.ml_shadow_mode),
    ('candle_fetch_limit', cfg.candle_fetch_limit >= 2000),
    ('dry_run', not cfg.dry_run),
]
for name, ok in checks:
    print(('OK' if ok else 'FAIL'), name)
"
```

❌ Herhangi biri FAIL → düzelt.

---

## Adım 4: Aktif Strateji Doğrulama

```powershell
python -c "
import json, os
p = 'analysis/strategy_active.json'
if not os.path.exists(p):
    print('MISSING strategy_active.json!')
    exit(1)
d = json.load(open(p))
c = d.get('combo', {})
checks = [
    ('hard_stop_loss_atr', c.get('hard_stop_loss_atr')),
    ('tp_atr_mult', c.get('tp_atr_mult')),
    ('trailing_activation_atr', c.get('trailing_activation_atr')),
    ('trailing_step_atr', c.get('trailing_step_atr')),
    ('partial_close_pct', c.get('partial_close_pct')),
    ('cooldown_bars', c.get('cooldown_bars')),
]
for name, val in checks:
    print(('OK' if val is not None else 'MISSING'), name, '=', val)
"
```

❌ Kritik alan eksikse (`hard_stop_loss_atr`, `tp_atr_mult`) → `/optimize` çalıştır.

> **Birim notu**: `partial_close_pct` JSON'da yüzde formdadır (örn: `8.0` = %8 margin).
> `indicator_combo.py` bu değeri `/100` ile dönüştürür. JSON'a decimal yazma.

---

## Adım 5: Oracle Sunucu Sağlık Kontrolü

```powershell
# Sunucuya bağlan ve strateji ile state kontrol et
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "python3 -c \"import json; s=json.load(open('logs/runtime/bot_state.json')); print('losses:', s.get('consecutive_losses'), '| pause:', s.get('pause_until'), '| highest:', s.get('highest_balance'))\""
```

- `consecutive_losses > 0` → ⚠️ loss streak, yeni trade olmayabilir
- `pause_until` dolu → ⚠️ bot paused; gerekirse sıfırla (bkz. `/live-deploy` Loss Streak Reset)

---

## Adım 6: Preflight Raporu

```
🛫 Live Trading Preflight
==========================
✅/❌ Tests (pytest)
✅/❌ Environment variables
✅/❌ BotConfig (risk, leverage, drawdown, ml_shadow=F, fetch=2000)
✅/❌ strategy_active.json (combo tam dolu)
✅/❌ Oracle sunucu erişimi
✅/❌ Bot state (no pause, no streak)

Status: ✅ HAZIR — /live-deploy çalıştırabilirsin
        ❌ ENGEL VAR — yukarıdaki adımları düzelt
```

## Kritik Durdurucu Kurallar
- ❌ Herhangi bir pytest fail
- ❌ API key eksik
- ❌ `strategy_active.json` yok veya kritik alan eksik
- ❌ `risk_per_trade > 0.05` veya `leverage > 10`
- ⚠️ Strateji 45+ gün eski → yeni GA run öner

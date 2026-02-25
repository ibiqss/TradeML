---
description: Live trading öncesi uçuş kontrol listesi. API bağlantısı, bakiye, risk limitleri, strateji doğrulama, env variables kontrolü.
---

# /live-preflight — Live Trading Öncesi Kontrol Workflow

Live bot'u başlatmadan önce tüm kritik kontrolleri yapan "uçuş öncesi checklist".

## Ne Zaman Kullanılır
- Live bot'u ilk kez başlatmadan önce
- Bot durduktan sonra tekrar başlatmadan önce
- Strateji değişikliği (`strategy_active.json` güncellemesi) sonrası
- Sunucu yeniden deploy sonrası

## Kontrol Listesi

### 1. Environment Variables
```powershell
# Gerekli değişkenler:
# BINANCE_API_KEY, BINANCE_API_SECRET
# TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (opsiyonel)
Get-Content .env | Select-String "API|TOKEN"
```
Eksik varsa → ❌ ENGELLE

### 2. Aktif Strateji Kontrolü
```powershell
py -c "
import json; d = json.load(open('analysis/strategy_active.json'))
print('Type:', d.get('strategy_type', '?'))
c = d.get('combo', {})
print('SL ATR:', c.get('hard_stop_loss_atr', '?'))
print('TP ATR:', c.get('tp_atr_mult', '?'))
print('Trail Step:', c.get('trailing_step_atr', '?'))
"
```
- Dosya yoksa → ❌ `/optimize` çalıştır önce
- Combo eksikse → ❌ GA run gerekli

### 3. BotConfig Doğrulama
```python
from live_trading.core.config import BotConfig
cfg = BotConfig()
assert cfg.risk_per_trade <= 0.05, "risk çok yüksek!"
assert cfg.leverage <= 10, "leverage çok yüksek!"
assert cfg.max_total_drawdown <= 0.15, "drawdown limiti çok gevşek!"
# dry_run config'ten değil, --live flag'den kontrol edilir
```

### 4. API Bağlantı Testi
```python
from live_trading.core.exchange import create_exchange
exchange = create_exchange()
balance = exchange.fetch_balance()
print("USDT:", balance['USDT']['free'])
```
Bağlanamıyorsa → ❌ ENGELLE

### 5. Bakiye Kontrolü
- Minimum trade için yeterli bakiye var mı? (`min_notional=5.0 USDT`)
- Beklenmedik açık pozisyon var mı?

### 6. Oracle Sunucu Kontrolü
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "python3 --version; cat ~/analysis/strategy_active.json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get(\"strategy_type\",\"?\"))'"
```

### 7. Bot State Kontrolü
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "cat ~/logs/runtime/bot_state.json 2>/dev/null || echo 'No state file'"
```
- `consecutive_losses > 0` → ⚠️ Önceki loss streak
- `pause_until` not null → ⚠️ Bot duraklamış, state sıfırla

## Başlatma
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux new-session -d -s bot 'cd ~ && python3 live_trading/live_botv2.py --live'"
```
> ⚠️ `--live` flag'i ZORUNLU! Yoksa dry-run modunda kalır.

## Sonuç Raporu
```
🛫 Live Trading Preflight Raporu
=================================
✅/❌ Environment Variables
✅/❌ strategy_active.json (combo params)
✅/❌ BotConfig (risk, leverage, drawdown)
✅/❌ API Bağlantısı
✅/❌ Bakiye ≥ min_notional
✅/❌ Oracle sunucu erişimi
✅/❌ Bot state temiz (no pause, no streak)

Status: ✅ HAZIR / ❌ ENGEL VAR
```

## Kritik Durdurucu Kurallar
- ❌ API key eksik veya geçersiz
- ❌ `strategy_active.json` yok
- ❌ Bakiye < min_notional
- ❌ Exchange'e bağlanılamıyor
- ⚠️ Strateji 30+ gün eski → yeni GA run öner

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
python -c "
import json; d = json.load(open('analysis/strategy_active.json'))
print('Tip:', d.get('type', '?'))
print('Sharpe:', d.get('sharpe_ratio', '?'))
print('MaxDD:', d.get('max_drawdown', '?'))
print('PF:', d.get('profit_factor', '?'))
print('Trades:', d.get('total_trades', '?'))
"
```
- Sharpe < 1.2 → ⚠️ UYAR
- MaxDD > 15% → ⚠️ UYAR
- Dosya yoksa → ❌ GA ÇALIŞTIR önce `/optimize`

### 3. BotConfig Doğrulama
```python
from live_trading.core.config import BotConfig
cfg = BotConfig()
assert cfg.risk_per_trade <= 0.05, "risk çok yüksek!"
assert cfg.leverage <= 10, "leverage çok yüksek!"
assert cfg.dry_run == False, "Gerçek trade modunda mı?"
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

### 6. Veri Akışı Testi
```python
from live_trading.core.data_fetcher import DataFetcher
df = DataFetcher(cfg).get_candles("SOLUSDT", "15m", limit=5)
assert len(df) >= 5, "veri akışı kesilmiş!"
```

### 7. Son Kontrol: dry_run Modu
```python
# live_trading/core/config.py
# dry_run: bool = True  → Paper trade (güvenli)
# dry_run: bool = False → GERÇEK PARA ⚠️
```

## Sonuç Raporu
```
🛫 Live Trading Preflight Raporu
=================================
✅/❌ Environment Variables
✅/❌ strategy_active.json (Sharpe, MaxDD, PF)
✅/❌ BotConfig (risk_per_trade, leverage)
✅/❌ API Bağlantısı
✅/❌ Bakiye
✅/❌ Veri Akışı
✅/❌ dry_run ayarı

Status: ✅ HAZIR / ❌ ENGEL VAR
```

## Kritik Durdurucu Kurallar
- ❌ API key eksik veya geçersiz
- ❌ `strategy_active.json` yok
- ❌ Bakiye < min_notional
- ❌ Exchange'e bağlanılamıyor
- ⚠️ Strateji 30+ gün eski → yeni GA run öner

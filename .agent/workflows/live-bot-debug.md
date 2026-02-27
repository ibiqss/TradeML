---
description: Live bot'ta beklenmedik davranış, yanlış trade, fazla/az sinyal gibi sorunları tanıla ve düzelt.
---

# /live-bot-debug — Live Bot Hata Tanılama Workflow

Backtest-live uyuşmazlığı, yanlış exit, missing signal gibi sorunları sistematik tanılama.

// turbo-all

## Ne Zaman Kullanılır
- Live bot backtest'ten farklı davranıyor
- Trade'ler çok erken veya çok geç kapanıyor
- Signal üretilmiyor veya çok fazla üretiliyor
- Exit tipi yanlış görünüyor (partial çok erken, stale çok geç vb.)
- Bot hata veriyor / exception logları gözlemlendi

---

## Adım 1: Log Analizi

```powershell
# Son 100 satır bot logu
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tail -100 ~/logs/live_bot.log"

# Trade logları (entry/exit)
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tail -50 ~/logs/trade.log"

# Hata logları
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "grep -i 'error\|critical\|exception' ~/logs/live_bot.log | tail -30"
```

---

## Adım 2: Aktif Strateji & Config Uyum Kontrolü

```powershell
# Sunucudaki strateji
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "python3 -c \"import json; c=json.load(open('analysis/strategy_active.json'))['combo']; print('SL:', c.get('hard_stop_loss_atr')), print('TP:', c.get('tp_atr_mult')), print('partial_pct:', c.get('partial_close_pct')), print('cooldown:', c.get('cooldown_bars'))\""

# Yerel strateji ile karşılaştır
python -c "import json; c=json.load(open('analysis/strategy_active.json'))['combo']; print('SL:', c.get('hard_stop_loss_atr')); print('TP:', c.get('tp_atr_mult')); print('partial_pct:', c.get('partial_close_pct')); print('cooldown:', c.get('cooldown_bars'))"
```

Eğer sunucu ve yerellik farklıysa → deploy edilmemiş. `/live-deploy` çalıştır.

---

## Adım 3: Exit Sorunları Tanılama

### Partial close çok erken tetikleniyor?
- `combo.partial_close_pct` JSON'da kaç? (örn: `8.0` → %8 margin = %0.8 price @ 10x)
- `indicator_combo.py` metadata'da `combo_partial_close_pct` var mı? (/ 100 dönüşüm yapıldı mı?)
- `exit_engine._check_partial_close` → `pos.combo_partial_close_pct` kullanıyor mu config yerine?

```python
# Hızlı kontrol
from live_trading.core.models import Position
from dataclasses import fields
print([f.name for f in fields(Position) if 'combo' in f.name])
# combo_partial_close_pct, combo_partial_size, combo_stale_* etc. görünmeli
```

### Stale exit hiç tetiklenmiyor veya çok erken?
- `combo.stale_timeout_bars` ve `combo.stale_min_profit` JSON'da var mı?
- `_check_stale_exit` → `pos.combo_stale_timeout_bars` kullanıyor mu config yerine?

### Trailing stop çalışmıyor?
- `combo.trailing_activation_atr` ve `combo.trailing_step_atr` JSON'da var mı?
- Position'da `combo_trail_activation` ve `combo_trail_step` set edilmiş mi?

---

## Adım 4: Signal Sorunları Tanılama

### Signal üretilmiyor?
1. `candle_fetch_limit = 2000` mi? (config.py)
2. `get_analysis_candles(min_bars=2000)` mi? (bot.py)
3. `len(df) < 50` kontrolü → 50 bar warmup mu? (indicator_combo.py min=50 ama 2000 gerekli)
4. CVD tabanlı sinyal → kısa geçmişte çalışmaz, bot en az 2000 bar biriktirmeli

```powershell
# Data fetcher cache durumu (bot logunda)
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "grep -i 'candle_count\|analysis_candle' ~/logs/live_bot.log | tail -10"
```

### Signal çok fazla üretiliyor?
- Cooldown çalışıyor mu? `combo.cooldown_bars` > 0 mu?
- RSI guard açık mı? `filter_rsi_guard = True` mi?
- risk_engine `bars_since_loss` cooldown'u uyguluyor mu?

---

## Adım 5: Bot State Kontrolü

```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "cat ~/logs/runtime/bot_state.json"
```

Kontrol:
- `consecutive_losses` yüksekse → pause_until set edilmiştir, bot trade yapmaz
- `daily_pnl` çok negatifse → daily_loss_limit tetiklenmiş olabilir
- `highest_balance` düşükse → ATH drawdown hesabı bozuk

---

## Adım 6: Unit Test ile Confirm

```powershell
# Tüm testleri çalıştır
python -m pytest tests/ -q --tb=short

# Sadece exit testleri
python -m pytest tests/test_integration.py -v --tb=short -k "exit"

# Sadece risk testleri
python -m pytest tests/test_risk_and_config.py -v --tb=short
```

**Herhangi bir test fail ediyorsa → koda dönüp düzelt, deploy yapma.**

---

## Adım 7: Backtest ile Karşılaştır

```powershell
# Son 2 günlük backtest çalıştır (strategy_active.json ile)
python analysis/live_vs_backtest.py --days 7
```

**Not:** CVD path-dependent olduğu için kısa pencerede live/backtest tam eşleşmez.
Karşılaştırma için en az 30+ gün veri gerekir ve CVD sinyal karakteri (kaç tane LONG/SHORT ürettiği) önemli.

---

## Kritik Bilinen Sorunlar

| Sorun | Açıklama | Çözüm |
|-------|----------|-------|
| CVD live/backtest farklı | CVD path-dependent, kısa pencerede eşleşmez | Uzun pencerede karşılaştır |
| 3 kayıptan sonra 2h pause | risk_engine bunu otomatik açar (backtest'te yok) | state dosyasını sıfırla |
| ml_shadow exception | ml_rules modülü kaldırıldı | config'de ml_shadow_mode=False olmalı |
| partial_close çok erken | config default %2.2, combo %8 gerekli | combo_partial_close_pct Position'da olmalı |

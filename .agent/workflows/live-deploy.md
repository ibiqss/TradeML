---
description: Oracle Cloud'a live bot deploy et (dry veya real modda)
---

# Live Deploy — Oracle Cloud

> Bot her zaman Oracle Cloud sunucusunda çalışır, yerel makinede değil.
> Deploy her zaman `deploy/deploy.py` üzerinden yapılır — **ASLA manual SCP + tmux yapma!**

// turbo-all

## ⚠️ ZORUNLU: Deploy Öncesi Tam Kod Taraması (ATLANAMAZ!)

**HER deploy öncesinde agent (sen) aşağıdaki dosyaları SATIR SATIR okuyup kontrol edeceksin.**
**Bu adım ASLA atlanamaz. Kısayol yok. Yarım okuma yok. Outline yetmez — tam `view_file` zorunlu.**

### Taranacak Dosyalar ve Kontrol Noktaları:

#### 1. `live_trading/core/config.py`
- `view_file` ile BotConfig class'ını TAMAMEN oku
- Kontrol: `risk_per_trade` = 0.02 mi?
- Kontrol: `leverage` = 10 mu?
- Kontrol: `dry_run` = False mu?
- Kontrol: `max_total_drawdown` ≤ 0.10 mu?
- Kontrol: `ml_shadow_mode` = False mu? (ml_rules modülü kaldırıldı)
- Kontrol: `candle_fetch_limit` = 2000 mi? (CVD warmup için)
- Kontrol: Yeni eklenen her field'ın default değeri var mı?

#### 2. `live_trading/core/models.py`
- `view_file` ile Position dataclass'ını oku
- Kontrol: Combo exit alanları var mı?
  - `combo_partial_close_pct`, `combo_partial_size`
  - `combo_stale_min_profit`, `combo_stale_timeout_bars`
  - `combo_retrace_trigger`, `combo_retrace_exit_pct`
- Kontrol: `frozen=True` var mı?

#### 3. `live_trading/strategies/indicator_combo.py`
- `view_file` ile `analyze` metodunu oku
- Kontrol: metadata dict'te şunlar var mı?
  - `combo_partial_close_pct`, `combo_partial_size`
  - `combo_stale_min_profit`, `combo_stale_timeout_bars`
  - `combo_retrace_trigger`, `combo_retrace_exit_pct`
- Kontrol: `partial_close_pct` JSON'dan / 100 dönüşüm yapılıyor mu?
- Kontrol: ATR, SL, TP hesaplamaları backtest ile aynı mı?

#### 4. `live_trading/core/entry_engine.py`
- `view_file` ile TAMAMEN oku
- Kontrol: Position'a `_replace()` ile tüm combo exit alanları yazılıyor mu?
- Kontrol: SL/TP order placement'ta hata yönetimi var mı?
- Kontrol: Market order sonrası `fill_price` sıfır kontrolü var mı?

#### 5. `live_trading/core/exit_engine.py`
- `view_file` ile TAMAMEN oku
- Kontrol: `_check_stale_exit` → `pos.combo_stale_timeout_bars` kullanıyor mu?
- Kontrol: `_check_partial_close` → `pos.combo_partial_close_pct` kullanıyor mu?
- Kontrol: `_check_retrace_exit` → `pos.combo_retrace_trigger` kullanıyor mu?
- Kontrol: `close_position_with_pnl` → combo_cooldown risk_engine'e iletiliyor mu?
- Kontrol: SL health check'te `str(o["id"]) == str(sl_order_id)` var mı?
- Kontrol: `from datetime import datetime, timezone` var mı?
- Kontrol: `close_position_with_pnl`'de `cancel_all_open_orders()` var mı?

#### 6. `live_trading/core/order_executor.py`
- `view_file` ile TAMAMEN oku
- Kontrol: Market order retry = 3x mi?
- Kontrol: SL/TP retry = 2x mi?
- Kontrol: `cancel_all_open_orders()` var mı?

#### 7. `live_trading/core/risk_engine.py`
- `view_file` ile oku
- Kontrol: `calculate_position_size` → `risk_amount / sl_distance` (leverage bölmesi YOK)
- Kontrol: 3 kayıptan sonra 2h pause mantığı anlaşıldı mı? (backtest'te bu yok)

#### 8. `live_trading/core/bot.py`
- `view_file` ile `_process_symbol` ve `_sync_existing_position` oku
- Kontrol: `get_analysis_candles(min_bars=2000)` mi?
- Kontrol: `_sync_existing_position` → `datetime.now(timezone.utc)` mi?
- Kontrol: `import traceback` var mı?

### Tarama Sonucu Raporu:
Her dosya için tek satır:
```
✅ config.py — risk=0.02, leverage=10, dry_run=False, ml_shadow=False, fetch=2000
✅ models.py — 6 combo exit alanı mevcut, frozen=True
✅ indicator_combo.py — tüm combo exit params metadata'da
✅ entry_engine.py — position'a tüm combo exit alanları yazılıyor
✅ exit_engine.py — stale/partial/retrace combo param'lardan, timezone import var
✅ order_executor.py — 3x market, 2x SL/TP retry
✅ risk_engine.py — leverage bölmesi yok
✅ bot.py — min_bars=2000, datetime.now(timezone.utc)
```

**TEK BİR ❌ bile varsa → DÜZELT ve tekrar tara. Deploy yapmadan ilerleyemezsin.**

---

## Testleri Çalıştır

```powershell
python -m pytest tests/ -q --tb=short
```

**Hepsi geçmeden deploy yapma!** (Beklenen: 130+ passed, 0 failed)

---

## Stratejiyi Güncelle

Optimize edilmiş stratejiyi aktifleştir:
```powershell
# Optuna sonucu varsa
Copy-Item "analysis/strategy_optimized_cvd_divergence+fvg.json" "analysis/strategy_active.json"

# strategy_active.json içindeki partial_close_pct'nin DOĞRU BİRİMDE olduğunu kontrol et:
# combo.partial_close_pct = 8.0  (yüzde, /100 dönüşümü indicator_combo.py'de yapılıyor)
python -c "import json; d=json.load(open('analysis/strategy_active.json')); c=d['combo']; print('partial_close_pct:', c.get('partial_close_pct'), '| cooldown:', c.get('cooldown_bars'), '| SL:', c.get('hard_stop_loss_atr'))"
```

---

## Deploy Komutları

### 1. Preflight otomatik kontrol:
```powershell
py deploy/preflight_check.py
```

### 2. Tam deploy (preflight + upload + start + health check):
```powershell
py deploy/deploy.py
```

### 3. İzleme:
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux capture-pane -pt bot | tail -30"
```

### 4. Canlı izle:
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 -t "tmux attach -t bot"
```

### 5. Durdur:
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot"
```

## Loss Streak Reset (Gerekirse)

Bot loss streak'ten durmuşsa state'i sıfırla:
```powershell
# Sunucudaki state dosyasını oku
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "cat ~/logs/runtime/bot_state.json"

# Sıfırla (consecutive_losses ve pause_until temizle)
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "python3 -c \"import json; f=open('logs/runtime/bot_state.json','r+'); d=json.load(f); d['consecutive_losses']=0; d['pause_until']=None; f.seek(0); json.dump(d,f); f.truncate(); print('Reset OK')\""
```

## Sunucu Bilgileri
```
IP:       193.122.51.92
User:     opc
SSH Key:  C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key
Bot Path: ~/live_trading/
Strategy: ~/analysis/strategy_active.json
State:    ~/logs/runtime/bot_state.json
Python:   python3 (3.9)
Session:  tmux -t bot
```
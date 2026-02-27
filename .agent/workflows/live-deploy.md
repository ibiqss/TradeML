---
description: Oracle Cloud'a live bot deploy et (dry veya real modda)
---

# Live Deploy — Oracle Cloud

> Bot her zaman Oracle Cloud sunucusunda çalışır, yerel makinede değil.
> Deploy her zaman `deploy/deploy.py` üzerinden yapılır — **ASLA manual SCP + tmux yapma!**

// turbo-all

## ⚠️ ZORUNLU: Deploy Öncesi Kod Taraması (ATLANAMAZ!)

**HER deploy öncesinde agent (sen) aşağıdaki dosyaları TAM OLARAK okuyup kontrol edeceksin.**
**Bu adım ASLA atlanamaz. Kısayol yok. Yarım okuma yok.**

### Taranacak Dosyalar ve EKSTRA Kontrol Noktaları(Bunların dışında buglar da olabilir tam tarama):

#### 1. `live_trading/core/config.py`
- `view_file` ile BotConfig class'ını TAMAMEN oku
- Kontrol: `risk_per_trade` = 0.02 mi?
- Kontrol: `leverage` = 10 mu?
- Kontrol: `dry_run` = False mu?
- Kontrol: `max_total_drawdown` ≤ 0.10 mu?
- Kontrol: Yeni eklenen her field'ın default değeri var mı?

#### 2. `live_trading/core/entry_engine.py`
- `view_file` ile TAMAMEN oku (birden fazla parçada)
- Kontrol: `self.exchange.fetch_*()` çağrılarında `await` veya `inspect.isawaitable` var mı?
- Kontrol: `self.config.XYZ` — her XYZ BotConfig'te tanımlı mı?
- Kontrol: `order_executor.place_market_order()` sonucunda `await` var mı?
- Kontrol: SL/TP order placement'ta hata yönetimi var mı?

#### 3. `live_trading/core/exit_engine.py`
- `view_file` ile TAMAMEN oku (birden fazla parçada)
- Kontrol: SL health check'te `str(o["id"]) == str(sl_order_id)` kullanılıyor mu?
- Kontrol: SL replacement sonrası 60s delay var mı?
- Kontrol: `close_position_with_pnl`'de `cancel_all_open_orders()` çağrılıyor mu?
- Kontrol: `close_position_with_pnl`'de `register_close_exposure()` çağrılıyor mu?
- Kontrol: SL REPLACED için Telegram bildirimi KALDIRILDI MI?

#### 4. `live_trading/core/order_executor.py`
- `view_file` ile TAMAMEN oku
- Kontrol: `str(o["id"]) == str(order_id)` — tüm comparison'lar str() ile mi?
- Kontrol: `cancel_all_open_orders()` metodu var mı?
- Kontrol: Market order retry (3x) ve SL/TP retry (2x) doğru mu?

#### 5. `live_trading/core/risk_engine.py`
- `view_file` ile oku
- Kontrol: `register_open_exposure`, `register_close_exposure`, `can_open_exposure` metotları var mı?
- Kontrol: `calculate_position_size` — `risk_amount / sl_distance` formülü, leverage bölmesi YOK mu?

#### 6. `live_trading/core/bot.py`
- `view_file` ile hata handler'ları oku
- Kontrol: `import traceback` var mı?
- Kontrol: Error handler'larda `traceback.format_exc()` kullanılıyor mu?
- Kontrol: `_sync_existing_position` — startup'ta SL/TP order'ları doğru bulunuyor mu?

#### 7. `live_trading/core/data_fetcher.py`
- `view_file` ile `fetch_candles` ve `_to_dataframe` fonksiyonlarını oku
- Kontrol: `await self.exchange.fetch_ohlcv()` — await var mı?
- Kontrol: DataFrame constructor'a geçerli data veriliyor mu?

#### 8. `live_trading/strategies/indicator_combo.py`
- `view_file` ile `analyze` fonksiyonunu oku
- Kontrol: ATR, SL, TP hesaplamaları backtest ile aynı mı?

### Tarama Sonucu Raporu:
Her dosya için tek satır:
```
✅ config.py — risk=0.02, leverage=10, dry_run=False
✅ entry_engine.py — 3 exchange call, hepsi awaited
❌ exit_engine.py — str() eksik line 212
```

**TEK BİR ❌ bile varsa → DÜZELT ve tekrar tara. Deploy yapmadan ilerleyemezsin.**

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
1. Yerel makinede temiz state JSON oluştur
2. SCP ile `opc@193.122.51.92:~/logs/runtime/bot_state.json` üzerine yaz
3. `consecutive_losses: 0`, `pause_until: null` olmalı
4. Botu restart et

## Sunucu Bilgileri
```
IP: 193.122.51.92
User: opc
SSH Key: C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key
Bot Path: ~/live_trading/
Strategy: ~/analysis/strategy_active.json
State: ~/logs/runtime/bot_state.json
Python: python3 (3.9)
Session: tmux -t bot
```
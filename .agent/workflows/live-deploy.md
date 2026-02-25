---
description: Oracle Cloud'a live bot deploy et (dry veya real modda)
---

# Live Deploy — Oracle Cloud

> Bot her zaman Oracle Cloud sunucusunda çalışır, yerel makinede değil.
> Deploy öncesi `BotConfig.dry_run` ayarını kontrol et.

// turbo-all

## Ön Kontroller

1. `live_trading/core/config.py` içinde `BotConfig.dry_run` değerini kontrol et:
   - `dry_run: bool = True` → Paper trading (güvenli test)
   - `dry_run: bool = False` → GERÇEK para ile trade ⚠️

2. `analysis/strategy_active.json` güncel mi?
   ```powershell
   py -c "import json; d=json.load(open('analysis/strategy_active.json')); print('Type:', d.get('strategy_type','-')); c=d.get('combo',{}); print('SL ATR:', c.get('hard_stop_loss_atr')); print('TP ATR:', c.get('tp_atr_mult')); print('Trail:', c.get('trailing_step_atr'))"
   ```

## Deploy Adımları

3. Live trading kodunu Oracle'a upload et:
   ```powershell
   scp -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" -r "c:\Users\ibiş\Desktop\TradeBOTU\live_trading\" opc@193.122.51.92:~/live_trading/
   ```

4. Aktif stratejiyi upload et:
   ```powershell
   scp -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" "c:\Users\ibiş\Desktop\TradeBOTU\analysis\strategy_active.json" opc@193.122.51.92:~/analysis/
   ```

5. Eski bot'u durdur ve yeni bot'u başlat (tmux):
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot 2>/dev/null; tmux new-session -d -s bot 'cd ~ && python3 live_trading/live_botv2.py --live'; sleep 8; tmux capture-pane -pt bot | tail -25"
   ```
   > ⚠️ `--live` flag'i ZORUNLU! Yoksa dry-run modunda kalır.

6. Çıktıyı kontrol et — hata yoksa bot çalışıyor demektir.

## Loss Streak Reset (Gerekirse)

7. Bot loss streak'ten durmuşsa state'i sıfırla:
   - Yerel makinede temiz state JSON oluştur
   - SCP ile `opc@193.122.51.92:~/logs/runtime/bot_state.json` üzerine yaz
   - `consecutive_losses: 0`, `pause_until: null` olmalı
   - Botu restart et (adım 5)

## İzleme

8. Bot durumunu kontrol et:
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux capture-pane -pt bot | tail -30"
   ```

9. Canlı izle (interaktif):
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 -t "tmux attach -t bot"
   ```
   Çıkmak için: `Ctrl+B` sonra `D`

## Durdurma

10. Bot'u durdur:
    ```powershell
    ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot"
    ```

## Sunucu Bilgileri
```
IP: 193.122.51.92
User: opc
SSH Key: C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key
Bot Path: ~/live_trading/
Strategy: ~/analysis/strategy_active.json
State: ~/logs/runtime/bot_state.json
Python: python3
Session: tmux -t bot
```

---
description: Oracle Cloud'a live bot deploy et (dry veya real modda)
---

# Live Deploy — Oracle Cloud

> Bot her zaman Oracle Cloud sunucusunda çalışır, yerel makinede değil.
> Deploy öncesi `live_botv2.py` içindeki `dry_run` ayarını kontrol et.

// turbo-all

## Ön Kontroller

1. `live_botv2.py` dosyasında `BotConfig.dry_run` değerini kontrol et:
   - `dry_run: bool = True` → Paper trading (güvenli test)
   - `dry_run: bool = False` → GERÇEK para ile trade ⚠️

2. `.env` dosyasında API anahtarlarının doğru olduğunu kontrol et:
   ```powershell
   cat .env
   ```

3. Parametrelerin güncel olduğunu doğrula (optimization_results.json ile karşılaştır):
   ```powershell
   python -c "import json; d=json.load(open('analysis/optimization_results.json')); print('Son optimizasyon:', d['timestamp']); print('Trades:', d['metrics']['total_trades']); print('WR:', f\"{d['metrics']['win_rate']:.1f}%\"); print('PnL:', f\"+{d['metrics']['total_pnl_pct']:.0f}%\")"
   ```

## Deploy Adımları

4. Bot dosyasını Oracle'a upload et:
   ```powershell
   scp -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" "c:\Users\ibiş\Desktop\TradeBOTU\live_trading\live_botv2.py" opc@193.122.51.92:~/live_trading/
   ```

5. Eski bot'u durdur ve yeni bot'u başlat (tmux):
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot 2>/dev/null; tmux new-session -d -s bot 'cd ~/live_trading && python3 live_botv2.py'; sleep 8; tmux capture-pane -pt bot | tail -25"
   ```

6. Çıktıyı kontrol et — hata yoksa bot çalışıyor demektir.

## İzleme

7. Bot durumunu kontrol et:
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux capture-pane -pt bot | tail -30"
   ```

8. Canlı izle (interaktif):
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 -t "tmux attach -t bot"
   ```
   Çıkmak için: `Ctrl+B` sonra `D`

## Durdurma

9. Bot'u durdur:
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot"
   ```

## Sunucu Bilgileri
```
IP: 193.122.51.92
User: opc
SSH Key: C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key
Bot Path: ~/live_trading/
Python: python3
Session: tmux -t bot
```

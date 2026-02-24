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
   python -c "import json; d=json.load(open('analysis/strategy_active.json')); print('Sharpe:', d.get('sharpe_ratio')); print('MaxDD:', d.get('max_drawdown'))"
   ```

3. `.env` dosyasında API anahtarlarının doğru olduğunu kontrol et:
   ```powershell
   cat .env
   ```

## Deploy Adımları

4. Tüm değişen dosyaları Oracle'a upload et:
   ```powershell
   scp -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" -r "c:\Users\ibiş\Desktop\TradeBOTU\live_trading\" opc@193.122.51.92:~/live_trading/
   scp -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" "c:\Users\ibiş\Desktop\TradeBOTU\analysis\strategy_active.json" opc@193.122.51.92:~/analysis/
   ```

5. Eski bot'u durdur ve yeni bot'u başlat (tmux):
   ```powershell
   ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot 2>/dev/null; tmux new-session -d -s bot 'cd ~ && python3 live_trading/live_botv2.py --live'; sleep 8; tmux capture-pane -pt bot | tail -25"
   ```
   > ⚠️ `--live` flag'i ZORUNLU! Yoksa dry-run modunda kalır.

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
Strategy: ~/analysis/strategy_active.json
Python: python3
Session: tmux -t bot
```

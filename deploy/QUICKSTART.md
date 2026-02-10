# ⚡ Oracle Cloud — Hızlı Deploy

## 🖥️ Sunucu Bilgileri
```
IP: 193.122.51.92
User: opc
SSH Key: C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key
Bot Path: ~/live_trading/
```

---

## 🚀 Deploy Komutları

### 1️⃣ Bot Dosyasını Upload Et
```powershell
scp -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" "c:\Users\ibiş\Desktop\TradeBOTU\live_trading\live_botv2.py" opc@193.122.51.92:~/live_trading/
```

### 2️⃣ Bot'u Başlat (tmux)
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot 2>/dev/null; tmux new-session -d -s bot 'cd ~/live_trading && python3 live_botv2.py'; sleep 8; tmux capture-pane -pt bot | tail -25"
```

### 3️⃣ Bot Durumunu Kontrol Et
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux capture-pane -pt bot | tail -30"
```

### 4️⃣ Botu Sürekli Canlı İzle
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 -t "tmux attach -t bot"
```

### 5️⃣ Bot'u Durdur
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot"
```

---

## 📊 Aktif Strateji (Şubat 2026)

**WAE + T3 + ADX + DI — 7-Layer Multi-Timeframe**
```
LONG:  T3↑ + WAE💥×0.5 + ADX>11 + DI+ + 1H↑ + !4H↓ + Green Vol↑ + 3 cons green
SHORT: T3↓ + WAE💥×0.5 + ADX>37.7 + DI- + 1H↓ + !4H↑ + Red Vol↑
```

| Parametre | Değer |
|-----------|-------|
| ADX Threshold (L/S) | 11 / 37.70 |
| SL | 2.17× ATR |
| TP | 1.0× ATR |
| Risk per Trade | %21 |
| Trailing Start | 2% (close-based) |
| Breakeven | 2.93% |
| Partial Close | 1.3% → %100 close |
| Stale Exit | 2 bar < %0.34 kâr |
| Max Time | 21 bar (~5.25 saat) |

**Backtest (GENETIC_V2):** 68.3% Win Rate | +14,211% PnL | 6.7% DD | 15.46 Sharpe | 189 trades

---

## 🔧 Sunucuya Bağlan (İnteraktif)
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92
```

Sonra:
```bash
tmux attach -t bot  # Bot loglarını canlı izle
```

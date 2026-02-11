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

## 📊 Aktif Strateji (Şubat 2026 — OPTIMIZED)

**WAE + T3 + ADX + DI — 7-Layer Multi-Timeframe**
```
LONG:  T3↑ + WAE💥×0.5 + ADX>11 + DI+ + 1H↑ + !4H↓ + Vol>0.97
SHORT: T3↓ + WAE💥×0.5 + ADX>13.09 + DI- + 1H↓ + !4H↑ + RSI<62.81
```

| Parametre | Değer |
|-----------|-------|
| ADX Threshold (L/S) | 11 / 13.09 |
| SL | 1.71× ATR |
| TP | 1.0× ATR |
| Risk per Trade | %15.6 |
| Breakeven | 2.35% |
| Partial Close | 1.1% → %86.1 close |
| Stale Exit | 4 bar < %0.65 kâr |
| Max Time | 24 bar (~6 saat) |

**Backtest (Optimized, 12 ay):** 77.3% WR | +10,147% PnL | 4.2% DD | 12.62 Sharpe | 2,207 trades

---

## 🔧 Sunucuya Bağlan (İnteraktif)
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92
```

Sonra:
```bash
tmux attach -t bot  # Bot loglarını canlı izle
```

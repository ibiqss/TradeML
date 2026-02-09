# ⚡ Oracle Cloud - Hızlı Deploy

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


### 4️⃣ Botu sürekli canlı izleme
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 -t "tmux attach -t bot"
```

### 5️⃣ Bot'u Durdur
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92 "tmux kill-session -t bot"
```

---

## 📊 Aktif Strateji (Şubat 2026)

**Pure 3-Layer + 1H HTF Filter**
```
LONG:  T3↑ + WAE� + ADX>35 + 1H↑
SHORT: T3↓ + WAE💥 + ADX>35 + 1H↓
```

| Parametre | Değer |
|-----------|-------|
| ADX Threshold | 35 |
| SL | 3.5x ATR |
| TP | 3.0x ATR |
| Trailing Start | 3% |
| Breakeven | 5% |

**Backtest Sonucu:** 61.9% Win Rate, +56.9% PnL

---

## 🔧 Sunucuya Bağlan (İnteraktif)
```powershell
ssh -i "C:\Users\ibiş\Desktop\ssh\ssh-key-2026-02-01.key" opc@193.122.51.92
```

Sonra:
```bash
tmux attach -t bot  # Bot loglarını canlı izle
```

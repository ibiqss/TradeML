# ⚡ Oracle Cloud - Hızlı Kurulum

## 🎯 Özet (5 Dakika)

### 1️⃣ Oracle Cloud Hesabı Aç
https://www.oracle.com/cloud/free/
- Kredi kartı iste**cek** ama **ÜCRET YOK**
- Always Free tier sonsuza kadar ücretsiz

### 2️⃣ VM Oluştur
```
Compute > Instances > Create Instance
Name: trading-bot
Image: Ubuntu 22.04
Shape: VM.Standard.E2.1.Micro (Always Free)
```

### 3️⃣ SSH Bağlan
```powershell
# Windows PowerShell
ssh -i downloaded-key.key ubuntu@YOUR_PUBLIC_IP
```

### 4️⃣ Kurulum Script'i
```bash
# Sunucuda:
curl -O https://raw.githubusercontent.com/YOUR-REPO/TradeBOTU/main/deploy/setup_server.sh
chmod +x setup_server.sh
./setup_server.sh
```

### 5️⃣ Bot Dosyalarını Upload Et
```
WinSCP veya FileZilla:
- Host: YOUR_PUBLIC_IP
- User: ubuntu
- SSH Key: downloaded-key.key
- Upload: Tüm TradeBOTU klasörünü
```

### 6️⃣ .env Dosyasını Düzenle
```bash
nano ~/TradeBOTU/.env
```

Değiştir:
```env
BINANCE_API_KEY=your_real_key
BINANCE_API_SECRET=your_real_secret
TELEGRAM_TOKEN=your_token
TELEGRAM_CHAT_ID=your_chat_id
```

### 7️⃣ Systemd Servis Kur
```bash
cd ~/TradeBOTU
sudo cp deploy/tradingbot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start tradingbot
sudo systemctl enable tradingbot
```

### 8️⃣ Kontrol Et
```bash
# Durum
sudo systemctl status tradingbot

# Loglar
sudo journalctl -u tradingbot -f
```

---

## ✅ Tamamdır!

Bot artık 7/24 Oracle Cloud'da çalışıyor!

**Telegram'ı Kontrol Et:**
- "🟢 Bot Started" mesajı gelmeli

**Komutlar:**
```bash
# Restart
sudo systemctl restart tradingbot

# Stop
sudo systemctl stop tradingbot

# Logları izle
tail -f ~/TradeBOTU/logs/bot_*.log
```

---

## 🆘 Sorun mu var?

1. **Bot çalışmıyor:**
```bash
cd ~/TradeBOTU
source venv/bin/activate
python start_bot.py
# Hatayı oku
```

2. **Telegram mesaj gelmiyor:**
- .env dosyasını kontrol et
- Token ve Chat ID doğru mu?

3. **Bağlantı hatası:**
```bash
# Python paketlerini yeniden kur
source venv/bin/activate
pip install --upgrade -r requirements.txt
```

---

## 📞 İletişim

Sorun olursa `oracle_cloud_setup.md` dosyasına detaylı bak!

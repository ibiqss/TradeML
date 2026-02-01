# Oracle Cloud Free Tier - Bot Deployment Rehberi

## 🎯 Genel Bakış
Oracle Cloud Free Tier ile trading botunu 7/24 ücretsiz çalıştırabilirsin.

**Free Tier İçeriği:**
- 2x AMD VM (1/8 OCPU, 1GB RAM) - **ALWAYS FREE**
- 4x ARM VM (24GB RAM total) - **ALWAYS FREE** 
- 200GB Block Storage
- 10TB/ay Outbound Traffic

---

## 📝 Adım 1: Oracle Cloud Hesabı Açma

1. **Siteye Git:** https://www.oracle.com/cloud/free/
2. **Sign Up for Free** butonuna tıkla
3. **Bilgileri Doldur:**
   - Email, İsim, Ülke (Turkey)
   - Kredi kartı isteyecek ama **ÜCRETSİZ** (doğrulama için)
   - Deneme süresi bitince otomatik ücretlendirme YOK
4. **Email Doğrulama** yap
5. **Cloud Console**'a giriş yap

---

## 🖥️ Adım 2: VM Instance Oluşturma

### Console'da:
1. **Compute > Instances** menüsüne git
2. **Create Instance** butonuna tıkla

### Ayarlar:
```
Name: trading-bot
Image: Ubuntu 22.04
Shape: 
  - VM.Standard.E2.1.Micro (Always Free)
  - 1 OCPU, 1GB RAM
  
Network:
  - Create new VCN (default)
  - Assign public IP: YES
  
SSH Keys:
  - Generate SSH key pair
  - İndir ve sakla!
```

3. **Create** butonuna bas
4. **Public IP adresini** kopyala (örn: 140.238.xxx.xxx)

---

## 🔓 Adım 3: SSH ile Bağlanma

### Windows'tan (PowerShell):
```powershell
# SSH key'in olduğu klasöre git
cd C:\Users\ibiş\Downloads

# Bağlan (IP'yi kendi IP'nle değiştir)
ssh -i ssh-key-2024-02-01.key ubuntu@140.238.xxx.xxx
```

### İlk bağlantıda "yes" yazıp Enter'a bas

---

## 📦 Adım 4: Sunucuyu Hazırlama

Sunucuya bağlandıktan sonra şu komutları çalıştır:

```bash
# Sistem güncellemesi
sudo apt update && sudo apt upgrade -y

# Python ve gerekli paketler
sudo apt install -y python3.11 python3-pip git screen nano

# Pip güncelle
pip3 install --upgrade pip

# Zaman dilimini ayarla
sudo timedatectl set-timezone Europe/Istanbul
```

---

## 📤 Adım 5: Bot Dosyalarını Yükleme

### Seçenek A: GitHub (Önerilen)
```bash
# Eğer GitHub repo'n varsa
git clone https://github.com/KULLANICIADI/TradeBOTU.git
cd TradeBOTU
```

### Seçenek B: Manuel Upload (SFTP)
WinSCP veya FileZilla kullan:
```
Host: 140.238.xxx.xxx
User: ubuntu
SSH Key: downloaded-key.key
```

Bot klasörünü upload et.

---

## 🔧 Adım 6: Botu Kurma

```bash
# Bot klasörüne git
cd ~/TradeBOTU

# Virtual environment oluştur
python3 -m venv venv
source venv/bin/activate

# Dependencies kur
pip install -r requirements.txt

# .env dosyasını düzenle
nano .env
```

**.env Örneği:**
```env
BINANCE_API_KEY=your_api_key_here
BINANCE_API_SECRET=your_secret_here
TELEGRAM_TOKEN=your_telegram_token
TELEGRAM_CHAT_ID=your_chat_id
TESTNET=False
PAPER_TRADING=True
```

`Ctrl+O` ile kaydet, `Ctrl+X` ile çık.

---

## 🚀 Adım 7: Botu Çalıştırma

### Screen ile (Basit Yöntem):
```bash
# Screen session başlat
screen -S tradingbot

# Venv aktif et
source venv/bin/activate

# Botu çalıştır
python start_bot.py

# Screen'den çık (bot çalışmaya devam eder)
# Ctrl+A sonra D tuşuna bas
```

**Geri dönmek için:**
```bash
screen -r tradingbot
```

---

## 🔄 Adım 8: Systemd Servisi (7/24 Otomatik)

Daha profesyonel kurulum için:

```bash
# Servis dosyası oluştur
sudo nano /etc/systemd/system/tradingbot.service
```

**İçeriği:**
```ini
[Unit]
Description=Trading Bot
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/TradeBOTU
Environment="PATH=/home/ubuntu/TradeBOTU/venv/bin"
ExecStart=/home/ubuntu/TradeBOTU/venv/bin/python start_bot.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

**Servisi Aktif Et:**
```bash
# Systemd'yi yenile
sudo systemctl daemon-reload

# Servisi başlat
sudo systemctl start tradingbot

# Boot'ta otomatik başlat
sudo systemctl enable tradingbot

# Durumu kontrol et
sudo systemctl status tradingbot

# Logları izle
sudo journalctl -u tradingbot -f
```

---

## 📊 Adım 9: Monitoring

### Logları İzleme:
```bash
# Canlı log takibi
tail -f logs/bot_*.log

# Sadece trade logları
tail -f logs/trades_*.log
```

### Bot Durumu:
```bash
# CPU/RAM kullanımı
htop

# Servis durumu
sudo systemctl status tradingbot
```

---

## 🛡️ Güvenlik İpuçları

1. **Firewall Aktif Et:**
```bash
sudo ufw enable
sudo ufw allow 22/tcp  # SSH
```

2. **API Key'leri Asla Paylaşma**
3. **SSH Key'i Güvenli Tut**
4. **.env Dosyası Permissions:**
```bash
chmod 600 .env
```

---

## 🔧 Sorun Giderme

### Bot Çalışmıyor:
```bash
# Logları kontrol et
sudo journalctl -u tradingbot -n 50

# Manuel test
cd ~/TradeBOTU
source venv/bin/activate
python start_bot.py
```

### Bağlantı Kesildi:
```bash
# Servis restart
sudo systemctl restart tradingbot
```

### RAM Doldu (1GB az gelirse):
ARM instance'a geç (24GB ücretsiz):
```
Shape: VM.Standard.A1.Flex
OCPU: 2
RAM: 12GB
```

---

## 📱 Telegram Notifications

Bot Oracle Cloud'da çalışırken tüm bildirimler Telegram'a gelecek:
- ✅ Bot Started
- 📈 Trade Signals
- 💰 Trade Results
- ⚠️ Errors

---

## 🎉 Tamamdır!

Artık botun 7/24 Oracle Cloud'da çalışıyor! 

**Kontrol:**
- Telegram'dan bildirim geldi mi?
- `sudo systemctl status tradingbot` yeşil mi?
- Loglar düzgün akıyor mu?

Herhangi bir sorun olursa Discord/Telegram'dan yaz! 🚀

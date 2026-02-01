#!/bin/bash
# Oracle Cloud - Trading Bot Setup Script
# Bu script'i sunucuda çalıştır

set -e  # Hata durumunda dur

echo "=========================================="
echo "  Trading Bot - Oracle Cloud Setup"
echo "=========================================="
echo ""

# Renk kodları
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 1. Sistem güncellemesi
echo -e "${GREEN}[1/7] Sistem güncelleniyor...${NC}"
sudo apt update && sudo apt upgrade -y

# 2. Python ve araçlar
echo -e "${GREEN}[2/7] Python ve gerekli araçlar kuruluyor...${NC}"
sudo apt install -y python3.11 python3-pip python3-venv git screen nano htop curl

# 3. Zaman dilimi
echo -e "${GREEN}[3/7] Zaman dilimi ayarlanıyor (Istanbul)...${NC}"
sudo timedatectl set-timezone Europe/Istanbul

# 4. Firewall
echo -e "${GREEN}[4/7] Firewall ayarlanıyor...${NC}"
sudo ufw --force enable
sudo ufw allow 22/tcp
echo -e "${YELLOW}   Firewall aktif - Sadece SSH açık${NC}"

# 5. Bot klasörü
echo -e "${GREEN}[5/7] Bot klasörü hazırlanıyor...${NC}"
cd ~
if [ ! -d "TradeBOTU" ]; then
    echo -e "${YELLOW}   Bot dosyalarını manuel upload etmelisin!${NC}"
    echo -e "${YELLOW}   WinSCP/FileZilla ile ~/TradeBOTU klasörünü oluştur${NC}"
else
    echo -e "${YELLOW}   TradeBOTU klasörü mevcut${NC}"
fi

# 6. Virtual Environment
if [ -d "TradeBOTU" ]; then
    echo -e "${GREEN}[6/7] Virtual environment oluşturuluyor...${NC}"
    cd ~/TradeBOTU
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    
    if [ -f "requirements.txt" ]; then
        echo -e "${GREEN}[7/7] Dependencies kuruluyor...${NC}"
        pip install -r requirements.txt
        echo ""
        echo -e "${GREEN}✅ Kurulum tamamlandı!${NC}"
        echo ""
        echo "Sonraki adımlar:"
        echo "1. .env dosyasını düzenle: nano .env"
        echo "2. Botu test et: python start_bot.py"
        echo "3. Screen ile çalıştır: screen -S bot"
        echo ""
    else
        echo -e "${YELLOW}⚠️ requirements.txt bulunamadı${NC}"
    fi
else
    echo -e "${YELLOW}⚠️ TradeBOTU klasörü bulunamadı${NC}"
    echo "Önce bot dosyalarını upload et!"
fi

echo "=========================================="
echo "  Kurulum Scripti Tamamlandı"
echo "=========================================="

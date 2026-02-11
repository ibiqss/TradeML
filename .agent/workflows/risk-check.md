---
description: Mevcut parametrelerin risk profilini kontrol et. Drawdown, position sizing, exposure limitleri, risk.yaml tutarlılığı.
---

# /risk-check — Risk Analizi Workflow

Mevcut strateji parametrelerinin risk profilini kapsamlı şekilde değerlendirir.

## Ne Zaman Kullanılır
- Live trading'e geçmeden önce
- Yeni parametreler bulduktan sonra
- Risk config dosyasını güncelledikten sonra
- Beklenmedik büyük kayıplardan sonra

## Adımlar

### 1. Risk Config Yükle
- Projedeki risk konfigürasyon dosyasını bul (grep ile `risk`, `config` ara)
- Mevcut limitleri oku ve göster:
  - Position limits (max position size, max positions)
  - Stop loss / take profit ayarları
  - Drawdown limitleri
  - Position sizing metodu
  - Exposure limitleri

### 2. Parametre-Config Tutarlılık Kontrolü
Backtest/strateji parametrelerini risk config ile karşılaştır:
- Risk per trade tutarlı mı?
- SL/TP değerleri makul mü?
- Max drawdown limiti tanımlı mı?
- Parametre dosyası ile config dosyası arasında çelişki var mı?

### 3. Backtest Risk Metrikleri
Mevcut parametrelerle bir backtest çalıştır (veya son sonuçları oku) ve kontrol et:
- **Max Drawdown**: Limit aşılıyor mu?
- **Consecutive Losses**: Üst üste kaç kayıp yaşanmış?
- **Worst Trade**: En büyük tek trade kaybı
- **Risk/Reward Ratio**: Ortalama kazanç / ortalama kayıp
- **Exposure**: Aynı anda açık pozisyon kapasitesi

### 4. Risk Raporu
```
🔍 Risk Analizi Raporu
=======================
✅ Position sizing: Config ile tutarlı
✅ Max drawdown: Limit dahilinde
⚠️ Consecutive losses: Dikkat edilmeli
❌ SL/TP oranı: R:R çok düşük → TP artırılmalı

Genel Risk Skoru: DÜŞÜK / ORTA / YÜKSEK
```

### 5. Aksiyonlar
- KRİTİK bulgular varsa → live trading'e geçme
- UYARI'lar varsa → düzeltmeleri öner
- Temiz rapor → live trading için onay ver

## Önemli Kurallar
- Risk config dosyası yoksa → kullanıcıyı uyar, oluşturmayı öner
- Parametreleri değerlendirirken **pazar koşullarını** da düşün
- Sadece metriklere bakma, **senaryoları** da değerlendir (flash crash, düşük likidite)

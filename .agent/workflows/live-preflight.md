---
description: Live trading öncesi uçuş kontrol listesi. API bağlantısı, bakiye, risk limitleri, parametre doğrulama, env variables kontrolü.
---

# /live-preflight — Live Trading Öncesi Kontrol Workflow

Live bot'u başlatmadan önce tüm kritik kontrolleri yapan "uçuş öncesi checklist".

## Ne Zaman Kullanılır
- Live bot'u ilk kez başlatmadan önce
- Bot durduktan sonra tekrar başlatmadan önce
- Parametreleri değiştirdikten sonra
- Sunucu değişikliği veya deploy sonrası

## Kontrol Listesi

### 1. Environment Variables
- `.env` dosyasını veya ortam değişkenlerini kontrol et
- API key/secret tanımlı mı?
- Eksik değişken varsa → ❌ ENGELLE, listele

### 2. API Bağlantı Testi
- Projede kullanılan exchange client'ını bul
- Exchange'e bağlanıp ping at
- API key izinleri yeterli mi? (trade, read)
- Bağlanamıyorsa → ❌ ENGELLE

### 3. Bakiye Kontrolü
- Kullanılabilir bakiyeyi sorgula
- Yeterli bakiye var mı? (minimum trade miktarını karşılıyor mu?)
- Beklenmedik açık pozisyon var mı?

### 4. Parametre Doğrulama
- Mevcut strateji parametrelerini yükle
- Parametreler tanımlı arama alanı sınırları içinde mi?
- Risk config ile tutarlı mı?
- Son güncelleme/optimizasyon tarihi ne? (30+ gün eskiyse uyar)

### 5. Risk Limitleri Kontrolü
- Risk config dosyasını oku
- Stop loss aktif mi?
- Max drawdown limiti tanımlı mı?
- Position sizing konfigüre edilmiş mi?
- Stop loss devre dışıysa → ❌ ENGELLE

### 6. Veri Akışı Testi
- Canlı/güncel veri çekilebildiğini doğrula
- Son birkaç mum verisi alınabiliyor mu?
- Veri akışı kesilirse ne olur? (fail-safe var mı?)

### 7. Deploy Kontrolleri (sunucudaysa)
- Service dosyası güncel mi?
- Log dizini yazılabilir mi?
- Disk alanı yeterli mi?

## Sonuç Raporu
```
🛫 Live Trading Preflight Raporu
=================================
✅/❌ Environment Variables
✅/❌ API Bağlantısı
✅/❌ Bakiye
✅/❌ Parametreler
✅/❌ Risk Limitleri
✅/❌ Veri Akışı
✅/❌ Deploy

Status: ✅ HAZIR / ❌ ENGEL VAR
```

## Durma Koşulları
Şu durumlarda live trading'i **KESİNLİKLE ENGELLE**:
- ❌ API key eksik veya geçersiz
- ❌ Bakiye yetersiz
- ❌ Stop loss devre dışı
- ❌ Max drawdown limiti tanımsız
- ❌ Exchange'e bağlanılamıyor
- ⚠️ Parametreler 30+ gün eski (uyar, kullanıcının kararına bırak)

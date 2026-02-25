---
description: Commit edilmemiş değişikliklerin güvenlik ve kalite incelemesi. Hardcoded secret, mutation pattern, bot safety ve kod kalitesi kontrolleri.
---

# /code-review — Kod İnceleme Workflow

Commit edilmemiş değişikliklerin kapsamlı güvenlik ve kalite incelemesini yapar.

## Adımlar

### 1. Değişen Dosyaları Tespit Et
```bash
git diff --name-only HEAD
```

### 2. Güvenlik Kontrolleri (KRİTİK)
Her değişen dosyada şunları kontrol et:
- Hardcoded credentials, API anahtarları, tokenlar
- `.env` dosyasında sızdırılmış secret'lar
- Eksik input validasyonu
- Path traversal riskleri

### 3. Trading-Specific Kontroller (KRİTİK)
- **Position sizing**: `risk_amount / sl_distance` formülü — leverage bölmesi OLMAMALI
- **SL koruması**: Pozisyon SL'siz kalabiliyor mu? (place-before-cancel pattern mi?)
- **Order retry**: Market/SL/TP order'larda retry var mı?
- **Emergency handling**: SL fail + close fail durumunda Telegram alert var mı?
- **PnL tracking**: Exchange-side close'larda PnL kaydediliyor mu?
- **Mutation**: DataFrame veya Position objelerinde in-place mutation yok mu?
- **Lookahead bias**: Backtest'te gelecek veriye erişim yok mu?
- **Dead code**: Kaldırılmış exit'lere referans yok mu? (breakeven, early_exit)

### 4. Kod Kalitesi Kontrolleri (YÜKSEK)
- 50 satırdan uzun fonksiyonlar
- 800 satırdan uzun dosyalar
- 4'ten fazla iç içe nesting
- Eksik hata yönetimi (bare except, silent swallow)
- `print()` debug ifadeleri (production'da olmamalı)
- TODO/FIXME yorumları
- Eksik type annotation'lar
- Eksik docstring'ler (public API'ler)
- Inline import'lar (top-level'e taşınmalı)

### 5. Best Practice Kontrolleri (ORTA)
- Immutable pattern (frozen dataclass, `replace()` kullanımı)
- DataFrame'lerde `.copy()` kullanımı
- Constant/config kullanımı (magic number yok)
- `asyncio.to_thread` non-blocking call pattern

### 6. Rapor Oluştur
Her bulgu için:
- **Severity**: CRITICAL, HIGH, MEDIUM, LOW
- **Dosya**: Konum ve satır numarası
- **Sorun**: Açıklama
- **Düzeltme**: Önerilen çözüm

### 7. Karar
- **CRITICAL veya HIGH** bulgu varsa → Commit'i engelle, önce düzelt
- Sadece MEDIUM/LOW varsa → Onay ver, iyileştirme öner

> **ÖNEMLİ**: Güvenlik açığı veya korumasız pozisyon riski olan kodu asla onaylama!

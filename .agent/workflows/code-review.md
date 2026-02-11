---
description: Commit edilmemiş değişikliklerin güvenlik ve kalite incelemesi. Hardcoded secret, SQL injection, XSS, mutation pattern ve kod kalitesi kontrolleri.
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
- SQL injection açıkları (parameterized query kullanılmış mı?)
- XSS açıkları (HTML sanitize edilmiş mi?)
- Eksik input validasyonu
- Güvensiz bağımlılıklar
- Path traversal riskleri
- `.env` dosyasında sızdırılmış secret'lar

### 3. Kod Kalitesi Kontrolleri (YÜKSEK)
- 50 satırdan uzun fonksiyonlar
- 800 satırdan uzun dosyalar
- 4'ten fazla iç içe nesting
- Eksik hata yönetimi (bare except, silent swallow)
- `print()` debug ifadeleri (production'da olmamalı)
- TODO/FIXME yorumları
- Eksik type annotation'lar
- Eksik docstring'ler (public API'ler)

### 4. Best Practice Kontrolleri (ORTA)
- Mutation pattern'leri (immutable kullan)
- DataFrame'lerde in-place mutation
- Eksik testler (yeni kod için)
- Hardcoded magic number'lar (constant/config kullan)

### 5. Rapor Oluştur
Her bulgu için:
- **Severity**: CRITICAL, HIGH, MEDIUM, LOW
- **Dosya**: Konum ve satır numarası
- **Sorun**: Açıklama
- **Düzeltme**: Önerilen çözüm

### 6. Karar
- **CRITICAL veya HIGH** bulgu varsa → Commit'i engelle, önce düzelt
- Sadece MEDIUM/LOW varsa → Onay ver, iyileştirme öner

> **ÖNEMLİ**: Güvenlik açığı olan kodu asla onaylama!

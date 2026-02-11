---
description: Test-Driven Development döngüsü. Önce test yaz (RED), minimal implementasyon yap (GREEN), refactor et (IMPROVE). %80+ coverage hedefle.
---

# /tdd — Test-Driven Development Workflow

TDD döngüsünü takip ederek güvenli ve test edilmiş kod üretir.

## TDD Döngüsü
```
RED → GREEN → REFACTOR → REPEAT

RED:      Başarısız test yaz
GREEN:    Testi geçecek minimal kodu yaz
REFACTOR: Kodu iyileştir, testleri geçer tut
REPEAT:   Sonraki feature/senaryo
```

## Ne Zaman Kullanılır
- Yeni feature implementasyonunda
- Yeni fonksiyonlar/bileşenler eklerken
- Bug düzeltirken (önce bug'ı tekrarlayan test yaz)
- Mevcut kodu refactor ederken
- Kritik iş mantığı yazarken

## Adımlar

### 1. Interface/Tip Tanımları
- Input/output tipleri için interface veya dataclass tanımla
- Fonksiyon imzalarını belirle

### 2. Test Yaz (RED)
- Beklenen davranışı test eden test yaz
- pytest kullan
- Testi çalıştır ve **BAŞARISIZ** olduğunu doğrula
```python
import pytest

def test_calculate_signal():
    result = calculate_signal(price_data, params)
    assert result.direction == "BUY"
    assert result.confidence > 0.7
```

### 3. Minimal İmplementasyon (GREEN)
- Testi geçecek EN AZ kodu yaz
- Fazla kod yazma, sadece testi geçir
- Testi çalıştır ve **BAŞARILI** olduğunu doğrula

### 4. Refactor (IMPROVE)
- Kodu iyileştir (isim değişiklikleri, duplication kaldırma)
- Testlerin hâlâ geçtiğini doğrula
- Asla testleri bozma

### 5. Coverage Kontrolü
```bash
pytest --cov=src --cov-report=term-missing
```
- **%80 minimum** tüm kod için
- **%100 gerekli** finansal hesaplamalar, güvenlik kritik kod, çekirdek iş mantığı için

## Test Türleri

### Unit Tests (Fonksiyon seviyesi)
- Happy path senaryoları
- Edge case'ler (boş, None, max değerler)
- Hata koşulları
- Sınır değerleri

### Integration Tests (Bileşen seviyesi)
- API endpoints
- Veritabanı operasyonları
- Dış servis çağrıları

## Yapılacaklar / Yapılmayacaklar

**YAP:**
- ✅ Önce test yaz, sonra implementasyon
- ✅ Her değişiklikten sonra testleri çalıştır
- ✅ Edge case ve hata senaryolarını ekle
- ✅ pytest.mark ile testleri kategorize et

**YAPMA:**
- ❌ Testten önce implementasyon yazma
- ❌ Testleri çalıştırmayı atlatma
- ❌ Bir seferde çok fazla kod yazma
- ❌ İmplementasyon detaylarını test etme (davranışı test et)

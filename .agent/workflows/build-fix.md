---
description: Build/runtime hatalarını adım adım düzelt. Her seferinde bir hata, her düzeltmeden sonra doğrula, yeni hata tanıtma.
---

# /build-fix — Build Hatası Düzeltme Workflow

Build veya runtime hatalarını sistematik ve güvenli şekilde düzeltir.

## Adımlar

### 1. Hatayı Yeniden Üret

```powershell
# Syntax hataları
python -m py_compile live_trading/core/exit_engine.py

# Tam test suite
python -m pytest tests/ -q --tb=short

# Spesifik test dosyası
python -m pytest tests/test_live_core.py -v --tb=long

# Import testi (bot modülleri için)
python -c "from live_trading.core.bot import LiveTradingBot; print('OK')"
python -c "from live_trading.core.exit_engine import ExitEngine; print('OK')"
```

### 2. Hata Çıktısını Analiz Et
- Dosyaya göre grupla
- Önceliğe göre sırala: **syntax > import > runtime > logic**
- Her hata için bağlam bilgisini oku (hatanın 5 satır öncesi/sonrası)
- Özellikle şuna dikkat et: yeni eklenen `combo_*` alanlarda type annotation eksik mi?

### 3. Her Hata İçin (Tek Tek)
1. Hata bağlamını göster
2. Sorunu açıkla
3. Düzeltmeyi uygula
4. Import testini + pytest'i tekrar çalıştır
5. Hatanın çözüldüğünü doğrula

### 4. Durma Koşulları
- Düzeltme yeni hata tanıtıyorsa → geri al
- Aynı hata 3 denemeden sonra devam ediyorsa → farklı yaklaşım dene
- Kullanıcıya sor

### 5. Özet Rapor
```
✅ Düzeltilen hatalar: X
⚠️ Kalan hatalar: Y
❌ Tanıtılan yeni hatalar: Z (olmamalı!)
pytest: X passed, 0 failed
```

## Önemli Kurallar
- **Her seferinde TEK bir hata düzelt** — ardından pytest çalıştır
- **Asla** yeni hata tanıtma
- `from datetime import datetime, timezone` kontrolü — timezone import yoksa timezone.utc hata verir
- `Position` dataclass'a alan eklediysen `frozen=True` constraint'i ihlal etmemeye dikkat et — `_replace()` kullan

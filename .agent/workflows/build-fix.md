---
description: Build/runtime hatalarını adım adım düzelt. Her seferinde bir hata, her düzeltmeden sonra doğrula, yeni hata tanıtma.
---

# /build-fix — Build Hatası Düzeltme Workflow

Build veya runtime hatalarını sistematik ve güvenli şekilde düzeltir.

## Adımlar

### 1. Hatayı Yeniden Üret
```bash
python -m py_compile <dosya.py>       # syntax hataları
python <dosya.py>                      # runtime hataları
pytest                                 # test hataları
```

### 2. Hata Çıktısını Analiz Et
- Dosyaya göre grupla
- Önceliğe göre sırala (syntax > import > runtime > logic)
- Her hata için bağlam bilgisini oku (hatanın 5 satır öncesi/sonrası)

### 3. Her Hata İçin (Tek Tek)
1. Hata bağlamını göster
2. Sorunu açıkla
3. Düzeltmeyi öner
4. Düzeltmeyi uygula
5. Build/test'i tekrar çalıştır
6. Hatanın çözüldüğünü doğrula

### 4. Durma Koşulları
Şu durumlarda dur:
- Düzeltme yeni hatalar tanıtıyorsa → düzeltmeyi geri al
- Aynı hata 3 denemeden sonra devam ediyorsa → farklı yaklaşım dene
- Kullanıcı durdurmak isterse

### 5. Özet Rapor
```
✅ Düzeltilen hatalar: X
⚠️ Kalan hatalar: Y
❌ Tanıtılan yeni hatalar: Z (olmamalı!)
```

## Önemli Kurallar
- **Her seferinde TEK bir hata düzelt** — güvenlik için
- Her düzeltmeden sonra **mutlaka doğrula**
- **Asla** yeni hatalar tanıtma
- Düzeltme yapamıyorsan **kullanıcıya sor**

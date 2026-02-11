---
description: Dead code tespiti ve güvenli temizlik. Kullanılmayan import, fonksiyon, değişken ve dosyaları bul, testlerle doğrulayarak sil.
---

# /refactor-clean — Dead Code Temizlik Workflow

Kullanılmayan kodu güvenli bir şekilde tespit eder ve temizler.

## Adımlar

### 1. Dead Code Analizi
Şu araçları kullan:
```bash
# Kullanılmayan import'ları bul
ruff check --select F401 .

# Kullanılmayan değişkenleri bul
ruff check --select F841 .

# Kullanılmayan fonksiyonları bul (grep ile)
# Her public fonksiyonu grep'le, kullanılmayanları listele
```

### 2. Bulguları Kategorize Et
- **GÜVENLİ**: Test dosyaları, kullanılmayan utility'ler, unused import'lar
- **DİKKATLİ**: API endpoint'leri, public fonksiyonlar (dışarıdan kullanılıyor olabilir)
- **TEHLİKELİ**: Config dosyaları, entry point'ler, __init__.py içindeki export'lar

### 3. Rapor Oluştur
`.reports/dead-code-analysis.md` dosyasına yaz:
- Dosya yolu
- Kullanılmayan öğe
- Kategori (GÜVENLİ/DİKKATLİ/TEHLİKELİ)
- Önerilen aksiyon

### 4. Güvenli Silme Prosedürü
Sadece **GÜVENLİ** kategorisindekiler için:

1. Mevcut testleri çalıştır → hepsinin geçtiğini doğrula
2. Dead code'u sil
3. Testleri tekrar çalıştır → hepsinin hâlâ geçtiğini doğrula
4. Test başarısız olursa → silmeyi geri al

### 5. Özet
```
🗑️ Silinen: X öğe
⚠️ Manuel inceleme gerektiren: Y öğe
✅ Testler: Hepsi geçti
```

## Önemli Kurallar
- **Asla** test çalıştırmadan kod silme
- **DİKKATLİ** kategorisindekiler için kullanıcı onayı al
- **TEHLİKELİ** kategorisindekilerine dokunma
- Şüphen varsa → silme, kullanıcıya sor

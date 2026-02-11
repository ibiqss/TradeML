---
description: Genetik algoritma ile parametre optimizasyonu çalıştır. Normal veya refine mod, target-bests, sonuç kaydetme ve analiz.
---

# /optimize — Genetik Optimizasyon Workflow

Parametre optimizasyonunu çalıştırır, sonuçları analiz eder ve kaydeder.

## Ne Zaman Kullanılır
- Yeni strateji parametreleri aramak istediğinde
- Mevcut en iyi parametreleri rafine etmek istediğinde
- Farklı pazar koşullarına uyum sağlayacak parametreler bulmak istediğinde

## Adımlar

### 1. Proje Yapısını Keşfet
- Optimizer dosyasını bul (grep ile `class.*Optimizer`, `genetic`, `optimize` ara)
- Mevcut çalıştırma yöntemini anla (CLI argümanları, config dosyası, doğrudan çağrı)
- Search space tanımını bul
- Sonuçların nereye kaydedildiğini bul

### 2. Mod Seçimi
Kullanıcıya sor veya mesajdan belirle:
- **Normal mod**: Geniş arama alanında yeni parametreler bul
- **Refine mod**: Mevcut en iyi parametrelerin çevresinde ince arama yap
- **Target-bests**: N yeni best bulana kadar devam et
- Desteklenen modları optimizer kodundan oku

### 3. Ön Kontroller
- Historik verinin varlığını kontrol et
- CPU core sayısını göster (paralel çalışacaksa)
- Mevcut en iyi sonucu göster (varsa)
- Tahmini süreyi bildir (population × generations × evaluation süresi)

### 4. Optimizer'ı Başlat
- Kullanıcının istediği mod ve parametrelerle çalıştır
- Projedeki mevcut CLI veya API'yi kullan
- Progress bilgisi ver

### 5. Optimizasyon Sırasında İzle
- Yeni best bulunduğunda hemen kaydet (veri kaybı önleme)
- İndikatörlerin pre-compute edildiğinden emin ol
- Log dosyasını takip et

### 6. Sonuç Analizi
Optimizasyon bittiğinde:
- Önceki best vs yeni best karşılaştırması
- Parametrelerin anlamlı değişip değişmediğini kontrol et
- Overfitting riski değerlendirmesi (parametreler çok spesifik mi?)
- Out-of-sample doğrulama öner

## Önemli Kurallar
- Optimizasyon uzun sürebilir — kullanıcıyı süre hakkında bilgilendir
- **Overfitting'e dikkat**: Çok fazla generation çalıştırmak overfitting yapabilir
- Sonuçları **mutlaka** out-of-sample dönemde doğrula
- Sonuçları hemen kaydet — `KeyboardInterrupt` veya crash'e karşı

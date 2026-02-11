---
description: Yeni feature veya büyük değişiklik öncesi detaylı planlama. Gereksinimler, riskler ve adım adım uygulama planı oluştur. Kod yazmadan ÖNCE kullanıcı onayını BEKLEyin.
---

# /plan — Feature Planlama Workflow

Bu workflow, herhangi bir kod yazmadan önce kapsamlı bir uygulama planı oluşturmak için kullanılır.

## Ne Zaman Kullanılır
- Yeni feature başlatırken
- Büyük mimari değişiklikler yaparken
- Karmaşık refactoring işlemlerinde
- Birden fazla dosya/bileşen etkilenecekse

## Adımlar

### 1. Gereksinim Analizi
- Kullanıcının isteğini net olarak yeniden ifade et
- Başarı kriterlerini listele
- Varsayımları ve kısıtlamaları belirle
- Gerekirse açıklayıcı sorular sor

### 2. Mevcut Yapı İncelemesi
- Mevcut codebase yapısını analiz et
- Etkilenecek bileşenleri belirle
- Benzer implementasyonları incele
- Tekrar kullanılabilir pattern'leri değerlendir

### 3. Adım Planı Oluştur
Her adım için şunları belirt:
- Spesifik, uygulanabilir aksiyon
- Dosya yolları ve konumları
- Adımlar arası bağımlılıklar
- Tahmini karmaşıklık (Yüksek/Orta/Düşük)
- Potansiyel riskler

### 4. Plan Formatı
```markdown
# Uygulama Planı: [Feature Adı]

## Gereksinimler
- [Gereksinim 1]
- [Gereksinim 2]

## Uygulama Aşamaları

### Aşama 1: [Aşama Adı]
1. **[Adım]** (Dosya: dosya/yolu.py)
   - Aksiyon: Yapılacak
   - Neden: Sebep
   - Bağımlılık: Yok / Adım X gerekli
   - Risk: Düşük/Orta/Yüksek

## Riskler & Azaltma Yolları
- **Risk**: [Açıklama]
  - Azaltma: [Nasıl çözülür]

## Başarı Kriterleri
- [ ] Kriter 1
- [ ] Kriter 2
```

### 5. Kullanıcı Onayı BEKLEyin
- Planı sunun ve "Devam edeyim mi?" diye sorun
- **KRİTİK**: Kullanıcı onay vermeden KESİNLİKLE kod yazmayın
- Değişiklik isterlerse planı güncelleyin

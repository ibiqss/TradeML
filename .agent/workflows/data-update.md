---
description: Historik veriyi güncelle ve veri kalitesini doğrula. Gap tespiti, NaN kontrolü, data quality raporu.
---

# /data-update — Veri Güncelleme & Doğrulama Workflow

Historik veriyi günceller ve veri kalitesini kapsamlı şekilde kontrol eder.

## Ne Zaman Kullanılır
- Backtest veya optimizasyon öncesinde veriyi güncellemek istediğinde
- Veri bozulması şüphesi olduğunda
- Yeni bir coin/pair eklemek istediğinde
- Uzun süredir veri güncellenmemişse

## Adımlar

### 1. Mevcut Veri Durumunu Kontrol Et
- Projedeki veri dizinini ve veri dosyalarını bul
- Her dosya için: satır sayısı, tarih aralığı, son güncelleme tarihi
- Veri güncelleme script'ini bul (grep ile `update`, `download`, `fetch` + `historical` ara)

### 2. Veriyi Güncelle
- Projede tanımlı olan güncelleme mekanizmasını kullan
- API rate limit'lerine dikkat et — retry logic ile çalıştır
- Güncelleme sırasında progress bilgisi ver
- **Mevcut veriyi güncellemeden önce yedekle** (veya append-only olduğundan emin ol)

### 3. Veri Kalitesi Kontrolleri
Güncelleme sonrası şunları kontrol et:

**Gap Kontrolü (Eksik Mumlar)**
- Ardışık timestamp'ler arasında beklenen aralıktan fazla boşluk var mı?
- Gap bulunursa → kaç tane, hangi tarihlerde

**NaN / Null Kontrolü**
- OHLCV sütunlarında NaN var mı?
- Volume sıfır olan mumlar var mı? (şüpheli)

**Tutarlılık Kontrolü**
- High >= Low her zaman doğru mu?
- Open ve Close, High-Low aralığında mı?
- Timestamp'ler kronolojik sırada mı?
- Duplikat timestamp var mı?

### 4. Data Quality Raporu
```
📊 Veri Kalitesi Raporu
========================
Dosya: [dosya adı]
Satır sayısı: X
Tarih aralığı: başlangıç → bitiş
Eksik mumlar: X
NaN değerler: X
Duplikat: X
Tutarlılık: ✅/❌

Genel Durum: ✅ VERİ TEMİZ / ⚠️ SORUNLAR VAR
```

### 5. Sorun Bulunursa
- Küçük gap'ler → forward fill veya interpolasyon öner
- Büyük gap'ler → API'den tekrar çekmeyi öner
- NaN değerler → interpolasyon veya drop öner
- Tutarsız değerler → o satırları drop et

## Önemli Kurallar
- API key'lerini env'den oku, asla hardcode etme
- Timezone-aware datetime kullan
- Update sonrası index'i resetle

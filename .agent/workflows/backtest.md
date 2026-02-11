---
description: Backtest çalıştır ve sonuçları analiz et. Parametre seti ile hızlıca test çalıştırıp detaylı performans raporu oluştur.
---

# /backtest — Backtest Çalıştırma & Analiz Workflow

Verilen parametre seti veya mevcut en iyi parametrelerle backtest çalıştırır ve sonuçları analiz eder.

## Ne Zaman Kullanılır
- Belirli bir parametre setiyle performansı test etmek istediğinde
- Mevcut en iyi parametreleri doğrulamak istediğinde
- Farklı zaman dilimlerinde (in-sample / out-of-sample) test yapmak istediğinde
- Yeni bir strateji değişikliği sonrası sonuçları görmek istediğinde

## Adımlar

### 1. Proje Yapısını Keşfet
- Backtest engine dosyasını bul (grep ile `class.*Backtest` veya `def.*backtest` ara)
- Parametre kaynak dosyasını bul (optimizasyon sonuçları, config dosyaları)
- Historik veri dizinini bul
- Mevcut çalıştırma yöntemini anla (script, modül, CLI)

### 2. Parametre Kaynağını Belirle
- Kullanıcı parametre verdiyse → o parametreleri kullan
- Verilmediyse → proje içindeki en son optimizasyon sonuçlarını veya default parametreleri yükle
- Gerekli dosyaları kontrol et: historik veri mevcut mu, backtest engine import edilebiliyor mu

### 3. Veri Kontrolü
- Veri dosyasının varlığını ve güncelliğini kontrol et
- Satır sayısı, tarih aralığı bilgisini göster
- Veri boş veya eksikse → kullanıcıyı uyar, `/data-update` öner

### 4. Backtest Çalıştır
- Projede tanımlı olan backtest engine'i kullanarak çalıştır
- Parametreleri doğru formatta geçir
- Hata olursa detaylı log ile bildir

### 5. Sonuç Raporu Oluştur
Şu metrikleri raporla (mevcut olanları):
- **Toplam Return** (%)
- **Win Rate** (%)
- **Profit Factor**
- **Max Drawdown** (%)
- **Sharpe Ratio**
- **Total Trades** / Win / Loss
- **Average Win vs Average Loss**

### 6. Risk Değerlendirmesi
- Max drawdown yüksekse → ⚠️ UYARI
- Win rate çok düşükse → ⚠️ UYARI
- Profit factor 1.0'ın altındaysa → ❌ KRİTİK
- Trade sayısı çok azsa (<30) → ⚠️ İstatistiksel anlam zayıf
- Overfitting riski varsa → out-of-sample test öner

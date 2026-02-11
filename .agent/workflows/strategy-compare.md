---
description: İki farklı strateji veya parametre setini A/B karşılaştır. Walk-forward validasyon ile tablolu rapor oluştur.
---

# /strategy-compare — Strateji A/B Karşılaştırma Workflow

İki farklı parametre setini veya strateji varyantını yan yana karşılaştırır.

## Ne Zaman Kullanılır
- Yeni parametreler buldun, eskiyle karşılaştırmak istiyorsun
- Farklı risk profilleri denemek istiyorsun
- Strateji değişikliğinin etkisini ölçmek istiyorsun

## Adımlar

### 1. Karşılaştırılacak Setleri Belirle
- **Set A**: Kullanıcının belirlediği veya mevcut best parametreler
- **Set B**: Kullanıcının verdiği alternatif parametreler veya bir preset
- Kullanıcı iki set belirtmediyse → mevcut best ile varsayılan preset'i karşılaştır
- Projede karşılaştırma fonksiyonu varsa onu bul ve kullan

### 2. Her İki Seti Aynı Veriyle Test Et
- Aynı historik veri üzerinde her iki seti çalıştır
- Walk-forward validasyon varsa kullan (veriyi N parçaya böl, her parçada ayrı test et)
- Tek periyot yanıltıcı olabilir — farklı pazar koşullarında performansı gör

### 3. Karşılaştırma Tablosu
```
| Metrik              | Set A           | Set B           | Fark    |
|---------------------|-----------------|-----------------|---------|
| Total Return (%)    |            12.5 |            15.2 | +2.7 ✅ |
| Win Rate (%)        |            58.3 |            55.1 | -3.2 ⚠️ |
| Profit Factor       |            1.85 |            2.10 | +0.25 ✅|
| Max Drawdown (%)    |           -8.2  |           -11.5 | -3.3 ⚠️ |
| Sharpe Ratio        |            1.42 |            1.65 | +0.23 ✅|
| Total Trades        |             156 |             143 | -13     |
```

### 4. Karar ve Öneriler
- Her iki setin güçlü/zayıf yönlerini listele
- Risk-adjusted return'e göre hangisi daha iyi → öner
- Drawdown artıyorsa → risk uyarısı ver
- Trade sayısı çok düştüyse → istatistiksel anlam uyarısı ver
- Tutarlılık: Tüm split'lerde tutarlı mı, yoksa tek bir dönemde mi parlıyor?

## Önemli Kurallar
- Karşılaştırmayı **aynı veri seti** üzerinde yap
- Mümkünse walk-forward ile test et — tek periyot yanıltıcı olabilir
- Risk-adjusted metrikler (Sharpe, Sortino) raw return'den daha önemli

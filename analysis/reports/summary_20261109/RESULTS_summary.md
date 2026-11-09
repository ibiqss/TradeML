# Sonuç raporu: CROWD denetimi, testler ve Ocak planı (30 Ekim – 9 Kasım 2026)

## Sonuç

- **Ölçümlerimiz dürüst.** Geleceği görme denetimi temiz, CROWD-F1 ham veriden bağımsız olarak yeniden hesaplandı ve birebir aynı çıktı.
- **F1'i geçen bir değişiklik bulunamadı.** 26 ayar denendi, hiçbiri önceden yazılmış kuralı geçmedi. Bu, F1'in en iyi olduğunu kanıtlamaz; F1 aynı veride seçildiği için her karşılaştırmaya avantajlı başlıyor.
- **Edge kanıtlanmış değil.** Geçmişte güçlü (Sharpe 1.80), ama paper'da 26 gün var. Gerçek bir Sharpe 1.5'u doğrulamak ~340 gün istiyor.
- **Plan:** Ocak 2027 başında ~200 $ ile yalnız CROWD. Canlı açılmadı; freeze, anahtarlar ve canlı mod kullanıcıda.

## Sunucuda şu an (9 Kasım)

26 günlük paper, 14 Ekim'den beri, emir yok:

| Bacak | Sınırsız | 200 $ | 1.000 $ | Düşüş (sınırsız) |
|---|---|---|---|---|
| A (limit emir) | +%5.20 | +%4.10 | +%5.14 | −%1.54 |
| B (A + volatilite) | +%9.44 | +%9.68 | +%9.48 | −%2.07 |
| C (alt genişliği) | +%3.10 | +%2.61 | +%3.05 | −%1.99 |
| D (BTC ücreti) | +%4.48 | +%3.45 | +%4.41 | −%1.36 |
| E (C + D + volatilite) | +%6.79 | +%6.57 | +%6.89 | −%2.37 |
| F (F1) | +%3.32 | +%2.13 | +%3.28 | −%2.07 |

- Ana satır F1 + K2C4: +%2.42. K2C4 hiç işlem açmadı, kâr tamamen F1'den.
- A'nın +5.20'sinin ~4.2 puanı iki günden geldi (29 Ekim, 8 Kasım). 29 Ekim'de A −%0.30'daydı. İki durum da gürültü aralığında.
- Eski 100 $ / A kuru hesabı 99.06 $ (−%0.9). 100 $'da BTC ve ETH çoğu gün atlanıyor, ayrıca stop var; payları ayrılmadı.
- Yeni: 12 kuru hesap (A–F × 200 / 1.000 $) 10 Kasım 00:00 UTC'de başlıyor. Anahtar almaz, mod her zaman `dry`.

## Ölçüm doğruluğu

| Kontrol | Sonuç |
|---|---|
| 12 maddelik zamanlama listesi | CROWD ve K2C4 temiz |
| Girişi 1–24 s geciktirme | Çöküş yok. CROWD 2 s'e kadar bedava, 24 s'te yarıya iner (1.76 → 0.78). K2C4 ilk saatte işlem başı −28 bps, sonra düz (1.50 → 1.36) |
| Verinin sonunu / başını kesme | Değer değişmiyor; paper seed'leri ısınmaya yetiyor |
| Canlı API ↔ Binance arşivi | Zaman kuralları doğru; 45 / 45 karar aynı |
| F1'in ham veriden yeniden hesabı | 1.688 / 1.688 gün aynı ağırlık, Sharpe 1.7634 = 1.7634 |
| Eski taramalar 10 bps gerçek maliyetle | 9 taramada dirilen kural yok |

Yapılamayan: gerçek borsa dolumlarıyla mutabakat (canlı işlem yok).

## Testler (F1 tabanı: Sharpe 1.80, son 11 ay 1.64, yıllık %66, düşüş −%22.1)

| Soru | Sonuç |
|---|---|
| Maliyet tamamen sıfır olsa | F1 Sharpe 1.83; yürütmede kalan kazanç yılda ~1.2 puan |
| Küçük sermaye (100–2.200 $, lot kuralı) | Sharpe 1.76–1.82; sermaye Sharpe'ı bozmuyor |
| 4σ felaket stopu | Maliyeti 0.01 Sharpe, en kötü gün −%7.2 → −%6.3; kalıyor |
| Sık analiz (saatlik, 4 saatlik, 15–00) | 1.53–1.74 |
| Dilimleme (3 parça) | 1.64–1.67; 00/08/16 düşüşü −%17.6'ya indiriyor, 200 $'a sığmıyor |
| Fiyat tepkisi çıkarılmış sinyal | 1.71, düşüş −%17.8 |
| Yüzdelik sıra | 1.60 |
| Yığılma hızı | 1.49 |
| Log oran | 1.69 |
| Oynaklığa göre boyut | 1.72 |
| Ayrı giriş / çıkış eşiği | 1.54 |
| Yöne göre hız | 1.42 |
| Göreli kalabalık / nötr | 1.21 / 0.84 |
| **Büyük hesap aynı yönde filtresi** | **1.86, kuralı geçmedi (P 0.36); en yakın aday** |

## Öğrenilen olgular

- Retail fiyatı takip ediyor: fiyat yükselince L/S oranı bir saat sonra düşüyor (BTC −0.40). Oran fiyatı öncelemiyor.
- F1'in kârı fiyattan (+57.5 puan/yıl); funding +0.1, maliyet −2.1.
- Genel BTC betası −0.06, ama pozisyonlu günlerin %23'ünde üç coin aynı yönde; o günlerde beta +0.75 / −0.89.
- Long taraf Sharpe 1.59, short 0.88. Short 2024–25 boğasında −0.57, son 11 ayda +1.62.
- Sert stoplar (%3–12) getiriyi düşürüyor, düşüşü azaltmıyor (A bacağı, 2026-10-15).
- Büyük hesap kalabalıkla aynı yöndeyken +30 bps, ayrışınca +16 bps; son 11 ayda tersi (+23 / +34).

## Süreçte yaptığım hatalar

- Büyük hesap testinde eksik günleri "ayrışma" saydım; bağımsız kontrolde bulundu ve düzeltildi (Sharpe 1.26 → 1.86).
- "Ortak bahis endişesi geçersiz" ve "sinyal kaza gibi davranmıyor" dedim; ilki yanlış, ikincisi dayanaksızdı.
- Funding carry, tasfiye ve token unlock'ı denenmemiş gibi önerdim; üçü de daha önce denenip elenmişti.
- 450 $ altında stratejinin bozulacağını ima ettim; ölçünce Sharpe'ı bozmadığı çıktı.
- "Kalabalık yığılırken girmek zararlı" ve "fiyat tepkisini çıkarmak iyileştirir" beklentilerim tutmadı.

## Açık riskler

- 2 ay daha paper stratejiyi kanıtlamaz, yalnız bozuk bir şey varsa yakalar. 87 günde artıda bitme ihtimali gerçek Sharpe 0 iken %50, 1.5 iken %77.
- Canlıda yalnız CROWD var: beklenen düşüş −%22 sınıfı (200 $'da ~−44 $), ileride daha kötüsü olabilir. K2C4'ün canlı yürütücüsü yok.
- Emir yolu son haliyle gerçek borsada denenmedi; ilk haftalar en küçük boyutla gitmeli.
- Backtest'te geçmiş veri onlarca kez kullanıldı; 200 $ simülasyonları bugünkü fiyatla sabit lot değeri varsayıyor.

## Bekleyen kararlar (kullanıcı)

1. Canlıya geçiş şartları henüz kayda geçmedi. Önerilen: 87 günlük paper kendi "kötü %10" sınırının üstünde (F1 −%4.8, A −%4.1), birim hatası yok, kuru hesap farkı açıklanabilir.
2. Büyük hesap filtresi ayrı kuru hesap bacağı olarak izlensin mi?
3. Canlıda hangi bacak: önerim F (F1).

## Kaynaklar

- Denetim: `analysis/reports/lookahead_20261030/`, `analysis/reports/shift_20261030/`, `analysis/reports/overfit_20261030/`
- Maliyet: `analysis/reports/cost_recheck_20261031/`
- Olgu: `analysis/reports/facts_20261031/`
- Testler: `analysis/reports/small_capital_20261109/`, `analysis/reports/critique_20261109/` (yöntem: `NASIL_TEST_ETTIK.md`)
- Sunucu: paper defterleri `tools/crowd_paper_lots.py`, kuru hesaplar `tools/crowd_dry_fleet.py`

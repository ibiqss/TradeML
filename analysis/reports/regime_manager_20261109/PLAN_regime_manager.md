# Plan — rejim yöneticisi: sabit portföy mü, rejime göre ağırlık mı (2026-11-09; sonuçlardan önce yazıldı)

**Soru.** F1, BREAK_AGAINST ve CROWD_COIL birlikte çalışırken, rejime göre risk dağıtmak sabit risk dağılımını geçiyor mu?

**Görülen.** Üç bacağın sonuçları ve 6 rejimli harita görüldü (`big_move_20261109`). Bacaklar aynı veride seçildi, bu üç portföyün de sonucunu şişirir. Karşılaştırma portföyler arasıdır, bacakların gerçek getirisini kanıtlamaz. Son 11 ay bağımsız değildir.

Araç `tools/regime_manager.py`, testler `tests/test_regime_manager.py`. Maliyet REAL_USDT_BNB. Parametre aramak yok; aşağıdaki sayılar sabittir.

## Rejim (karar 00:00 UTC, yalnız o gün bilinen veri)
BTC `tsmom` ≥ 0.5 UP, ≤ −0.5 DOWN, kalan RANGE. BTC `rv7_rv90`'ın kendi önceki 365 gündeki yüzdeliği ≥ 0.5 HIVOL, kalan LOVOL. Yüzdelik yoksa etiket NA ve o gün sabit ağırlık kullanılır. 6 hücre.

## Portföyler
Bacak netleri funding ve işlem maliyeti dahil, doğal boyutta. Ağırlıklar her ay başında yalnız o aydan önceki günlerle yeniden hesaplanır (genişleyen pencere, en az 365 gün; ilk ay 2023-03). Bütçe b toplamı 1, ağırlık w = b / σ (σ: bacağın geçmiş günlük std'si).

| portföy | bütçe |
|---|---|
| FIXED | her bacağa 1/3, hücreden bağımsız |
| REGIME | hücredeki geçmiş Sharpe S; b ∝ max(S, 0) |
| F1_PROTECTED | F1 1/3 sabit; kalan 2/3, BREAK_AGAINST ve CROWD_COIL arasında max(S, 0) ile |

Hücrede 30 günden az geçmiş varsa ya da tüm S ≤ 0 ise eşit bütçe. F1_PROTECTED'da iki bacağın S'i de ≤ 0 ise kalan bütçe eşit bölünür.

**Yeniden dengeleme maliyeti.** Günlük Σ |Δw| × bacağın o günkü ortalama brüt pozisyonu × 5 bps (taker tek yön). Üç portföye de uygulanır.

**Aynı risk.** Karşılaştırma için her portföy, değerlendirme döneminde FIXED'in gerçekleşen oynaklığına sabit bir çarpanla getirilir. Sharpe'ı etkilemez; DD ve toplamları karşılaştırılabilir yapar. F1 tek başına referans satırıdır.

## Karar
Dönemler: değerlendirme 2023-03 → 2026-10-14; önceki = < 2025-11; test = ≥ 2025-11.

Portföy, FIXED'i **geçti** sayılırsa hepsi:
1. Eşleştirilmiş durağan blok bootstrap (`gate_reeval.paired_gain`, 2000 çekiliş) P(Sharpe kazancı ≤ 0) ≤ 0.10.
2. Önceki ve test dönemlerinde Sharpe kazancı ≥ 0.
3. Plasebo: rejim etiketleri rastgele dairesel kaydırma ile bozulur (kayma ≥ 90 gün, 300 çekiliş), gerçek Sharpe'a ulaşan pay ≤ 0.10.

Geçemezse **FIXED kalır**. Geçen portföy Ocak planına girmez, ayrı paper bacağı olarak değerlendirilir.

Raporlanan: Sharpe, toplam, pozitif ay, pozitif çeyrek, MaxDD, en kötü 3 ay, en iyi 20 günün kâr payı, yeniden dengeleme maliyeti.

## Mekanizma (betimleyici, karar yok)
BREAK_AGAINST ve CROWD_COIL işlemlerinde (brüt, 72 s):
- Yönünde büyük hareketle biten işlemlerin (norm · yön ≥ 1.5) sayısı ve toplam brüt içindeki payı; kalan işlemlerin ortalaması.
- CROWD_COIL: giriş günü ya da tutma süresinde pozisyon yönünde 20 günlük kırılım olan / olmayan işlemler.
- Rejim hücresine göre işlem sayısı ve ortalama brüt (tüm dönem ve test).

CROWD_COIL kuralı: bir coinde `rv7_rv90`'ın kendi önceki 365 gündeki yüzdeliği ≤ 0.20 ve |z24| ≥ 0.75 ise, kalabalığın tersine gir (−işaret z24), 00:00 kararı, 72 s tut, tutarken aynı coinde yeni giriş yok, boyut girişte min(0.20 / yıllık σ, 2), coin ağırlığı 1/3, çıkış yalnız zaman.

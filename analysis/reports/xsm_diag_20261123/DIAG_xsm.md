# XSM neden sağlamlık testlerinden kaldı? — teşhis (2026-11-23, betimleyici)

Araç `tools/xsm_diagnose.py`, ham `diag.json`. Girdi: `xsm_robust_20261123/raw/grid_daily.parquet` (147 yapı, günlük net) ve
`data/snapshots/binance_um_1d_20261122`. Yeni aday değildir, deftere satır yazılmaz; hiçbir eşik veya kural buradan türetilmez.

## Özet
XSM'in kalması "kenar yok" demek değil, **"en iyi ayar seçilemez" ve "kenar 2024'ten önce yoktu"** demek. Üç bulgu:

1. **147 ayar istatistiksel olarak birbirinden ayırt edilemiyor.** 7D_K4'ün haftanın günlerine göre Sharpe'ları (0.19 … 1.45, aralık 1.25)
   "hepsinin gerçek kenarı aynı" boş hipotezinde beklenen gürültü aralığının içinde (boş medyan 0.95, %95 1.55; p 0.18). 147 yapının
   tamamının Sharpe dağılımı gürültünün bile **altında** (gözlenen std 0.31, boş medyan 0.38; p 0.88). Yani Pazar'ın 1.45'i şans;
   PBO 0.70 da bu durumda beklenen sonuç: hepsi aynıysa "en iyiyi" seçmek hep ortalamaya geri döner.
2. **Sıralama yıldan yıla tutmuyor.** Bir yılın Sharpe sıralamasıyla ertesi yılınki arasındaki Spearman: 2022→23 −0.55, 2023→24 0.14,
   2024→25 0.13, 2025→26 0.25. Bir yılın en iyi %10'u ertesi yıl ortalamadan farksız (ör. 2024→25: 1.80 vs 1.70). Walk-forward'un 0.67'de
   kalması bundan: her yıl "en iyi"yi seçmek gürültüyü seçmek.
3. **Kenar zamana bağlı.** Ailenin ortalaması (147 yapı eşit): 2022 Sharpe −0.86, 2023 0.05, 2024 1.62, 2025 2.50, 2026 1.64. 2022'de yapıların
   yalnız %21'i, 2023'te %59'u, 2024–2026'da %96–100'ü artıda. Kenar 2024'te başlıyor; bunun kalıcı bir rejim mi geçici mi olduğu veriden
   söylenemez.

## Ne zaman kaybediyor: momentum çöküşü
Aile ortalamasının günlük getirisi, eşit ağırlıklı uygun altcoin piyasasının o günkü hareketine ve önceki 30 güne göre (**aynı gün hareketi
önceden bilinmez; bu tablo işlem kuralı değildir**):

| önceki 30 gün | gün: düşüş (< −%3) | gün: yatay | gün: yükseliş (> +%3) |
|---|---|---|---|
| düşmüş (< −%15) | +62 bps (93 g) | +1 | **−45 bps, isabet %36** (120 g) |
| normal | +52 | +3 | +40 |
| yükselmiş (> +%15) | **−33 bps, isabet %35** (66 g) | +7 | +83 |

- Trend devam ederken kazanıyor, **trend döndüğü gün** kaybediyor. Düşüşten sonra sert yükselişte short'taki "kaybeden" coinler en sert
  sıçrayanlar oluyor (klasik momentum çöküşü). En kötü 10 günün 7'si piyasanın önceki 30 günde %4–24 düştüğü dönemlere denk geliyor.
- Piyasa yönüyle genel korelasyon ≈ 0 (−0.05): ortalamada nötr, ama dönüş günlerinde değil.
- BTC 200 günlük ortalamanın üstündeyken Sharpe 1.51, altındayken 0.89; dağılım (7 günlük getiri std'si) üçte birliklerinde 1.32 / 0.12 / 1.96
  (monoton değil, gürültülü). Bunlar kural adayı değildir.

## Sonuç
- Kenarın kaynağı aile düzeyinde (147 yapının hepsi tüm dönemde pozitif). Kırılgan olan **tek bir ayarın seçilmesi** ve **2022–2023'te kenarın
  olmaması**.
- Tek ayar yerine aile ortalaması seçim şansını ortadan kaldırır, ama 2022–2023 sorununu çözmez (orada ortalama da negatif / sıfır).
- Momentum çöküşü bilinen bir risk; yukarıdaki tablo aynı gün bilgisi kullandığı için ondan doğrudan kural çıkmaz. Önceden bilinen
  bir koruma (ör. düşüş sonrası boyut azaltma) ancak yeni bir ön kayıtla ve DATA_SEEN olarak denenebilir.

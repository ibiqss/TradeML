# CROWD birleşik tasarımın geçmişe uydurma kontrolü — ön kayıt (2026-10-15, sonuçlardan önce)

Hedef: genel olarak en yüksek getiri, geçmişe uydurmadan. Bugün tüm veriye bakarak kazanan: limit emir + hacim boyutu + kalabalık yaygınlığı + dinamik
oynaklık hedefleme (DVT60). Bu seçimin ne kadar uydurma olduğunu ölçen dört kontrol. Araç `tools/crowd_stack_robust.py`.
Motor ve tanımlar `tools/crowd_stack_sketch.py` ile aynı (P3, 2022-03 → 2026-10-14). Altcoin bacağı hariç (DD-eşitli testte getiriyi düşürdü).

## Menü (16 tasarım)
maliyet {taker, maker} × hacim boyutu {kapalı, açık} × yaygınlık boyutu {kapalı, açık} × DVT60 {kapalı, açık}.
Hacim ve yaygınlık ikisi açıksa çarpan ortalaması (S_BOTH); biri açıksa o çarpan. DVT ısınması sabit ölçekle.

## 1 — Yıllık ileriye kayan seçim
Her yılbaşı (2023, 2024, 2025, 2026) o güne kadarki veriyle (2022-03'ten) en yüksek Sharpe'lı tasarım seçilir, bir yıl uygulanır. Birleşik dışı-örnek eğri
2023-01 → 2026-10-14. Karşılaştırma aynı dönemde: her sabit tasarım, 16 tasarımın eşit ağırlıklı ortalaması (ENSEMBLE), resmî P3.
## 2 — Parametre platosu (tüm veride en iyi tasarım için)
Yaygınlık/hacim yüzdelik eşikleri {(0.3, 0.7), (1/3, 2/3), (0.4, 0.6)} × çarpanlar {(0.5, 1.5), (0.6, 1.4), (0.75, 1.25)}; DVT geriye bakış {30, 45, 60, 90, 120},
çarpan sınırı {(0.25, 2.0), (0.5, 1.5)}. Raporlanan: Sharpe dağılımı (min / medyan / maks), merkez ayarın sırası.
## 3 — Altcoinlere transfer
13 altcoinin her birinde kendi CROWD_MA200'ü üzerinde: BASE vs +hacim, +yaygınlık, +DVT60 (tek coin, taker). Kaç coinde Sharpe artıyor (tüm dönem).
## 4 — Çoklu deneme düzeltmesi
Tüm veride en iyi tasarım için deflated Sharpe olasılığı (Bailey–López de Prado), deneme sayısı N = 16 (bu menü) ve N = 300 (bugün projede yapılan
denemelerin kaba üst sınırı), günlük getirilerin çarpıklık/basıklığıyla.

## Karar
Final tasarım = yıllık ileriye kayan seçimin en sık seçtiği tasarım, ANCAK (a) platoda medyan Sharpe tüm-veri değerinin en az %90'ı, (b) altcoinlerin
≥ %60'ında eklenen bileşenler Sharpe'ı artırıyor, (c) N = 16 deflated Sharpe olasılığı ≥ 0.95. Bir bileşen (a)–(b)'den kalırsa çıkarılır.
Ayrıca rapor: ileriye kayan seçimin dışı-örnek getirisi, sabit kazanandan ne kadar düşük (uydurma payı).

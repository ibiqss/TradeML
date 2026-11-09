# Plan — kalabalık tahmini F1 içinde, dengeli gruplarla (2026-11-09; sonuçlardan önce yazıldı)

Neden: RESULTS_mechanism.md'de tahmin edilen yığılma grupları dengesizdi (496 / 1424) ve `high` kötü çıktı. **Yön o sonuçta görüldü**, bu yüzden bu çalışmadan çıkan en üst sonuç ayrı kuru hesap adayıdır; geçmiş veride bağımsız doğrulama sayılmaz.

Tahminler değişmez: `crowd_mechanism.walk_forward`, aylık yeniden eğitim, yalnız geçmiş. Hiçbir model veya özellik yeniden seçilmez. Kod `tools/crowd_forecast_f1.py`, test `tests/test_crowd_forecast_f1.py`.

Üç sinyal, hepsi z24 yönüyle işaretli (pozitif = kalabalığın daha çok yığılması bekleniyor):
- S24: M4 tahmini, 24 s.
- S72: M4 tahmini, 72 s.
- INC24: M4 − M3 tahmini, 24 s (fiyatın öngördüğünün üstüne kalabalığın kendi kısmı).

Etiket: epizot başında. Üç coinin **önceki tarihli** epizot başlangıçlarından (son 365 gün, en az 30 kayıt) %33 ve %67 eşikleri; `low` / `mid` / `high`. Epizot boyunca sabit. Eşik yoksa `missing`, filtre yok.

Olgu: her sinyal ve tercil için kontra yönde sonraki 24 s brüt bps (F1 günleri), n, gün kümeli t; half1, half2, test, tüm dönem.

Kural (sinyal başına bir tane, toplam 3): DROP_HIGH: `high` epizotları işlem görmez, geri kalan F1 aynen.
Kabul: F1'e karşı P(kazanç ≤ 0) ≤ 0.10 (bootstrap güven skoru), üç sinyalde BH q = 0.20, half1 / half2 / test Sharpe kazancı ≥ 0. Ayrıca taker 40 bps Sharpe raporlanır.
Güç: grup başına ~900 gözlemde fark ancak ~45–50 bps ise görülür.
Geçen F1'in yerine geçmez; 12 kuru hesabın yanına ayrı hesap adayı olur (kullanıcı onayıyla). Geçmezse bu sinyal kapanır; başka eşik veya tercil denenmez.

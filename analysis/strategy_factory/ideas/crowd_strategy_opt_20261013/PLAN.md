# Strateji içi iyileştirme (giriş / çıkış / boyut / sinyal uyumu) — plan (2026-10-13, sonuç hesaplanmadan)

Taban: CROWD_MA200 (A) ve TOP_FOLLOW (B) kuralları (tools/crowd_basket.py tanımları), saatlik yürütme, günlük 00:00 UTC karar,
10 bps/taraf + funding, coin başına 1/3 özsermaye birim. Araç `tools/crowd_strategy_opt.py`. Keşif seviyesi.

Varyantlar (her biri tek değişiklik; taban ile karşılaştırılır):
- X1 kazananı koştur: pozisyon 24h sonunda kârdaysa ve aynı yön sinyali sürüyorsa (A: z hâlâ eşiğin ötesinde aynı tarafta) tutulur;
  zarardaysa veya sinyal bittiyse kapanır (taban zaten her gün yeniden karar veriyor; fark: kârdaki pozisyon, z eşiği |z| > e'ye
  düşene kadar tutulur), e ∈ {0.0, 0.25}.
- X2 piramit: 24h sonunda kârdaysa ve sinyal sürüyorsa boyut × p (en çok 2 kat), p ∈ {1.5, 2.0}.
- X3 inanç boyutu: boyut = clip(|z| / 1.0, 0.5, s) (A için z, B için toptrader z/1.5), s ∈ {1.5, 2.0}; ortalama boyut seçim döneminde 1'e
  normalize edilir (yalnız seçim verisiyle).
- X4 sinyal uyumu (A+B tek kitap): coin başına w = wA + wB; uyumda toplam (en çok 1.5 birim), çelişkide net; karşılaştırma = A+B ayrı
  kolların eşit ağırlıklı toplamı (aynı brüt ölçekte).
Seçim dönemi: A için 2022-03-01 → 2025-10-31, B ve X4 için 2023-03-01 → 2025-10-31. Seçim ölçütü: seçim dönemi Sharpe ve maks DD'nin
ikisinin de tabandan iyi olması → "iyileştirir"; yalnız biri → "karışık". Test 2025-11-01 → 2026-10-11 dokunulmadan, son 3 ay ayrıca.
Raporlanır: toplam, Sharpe, maks DD, işlem başı ortalama kazanç/kayıp, kazanma oranı.

# Son aylardan çıkan dersler — geçmişte sınama sonuçları (2026-10-13, keşif)

Plan: PLAN.md (7786e41e + d814f15c, sonuçtan önce). Araç `tools/lessons40.py`; ham lessons.json.
Keşif = 2026-04-11 → 2026-10-11; sınama = 2022-03-01 → 2026-04-10. Net = yön × getiri − 20 bps; t haftalık kümelenmiş.

## Bölüm A — hipotezler (geçmişte doğrulanan: 0 / 10)
| hipotez | geçmiş n / net bps / t (3g · 7g) | son 6 ay net bps (3g · 7g) |
|---|---|---|
| H1 akıllı para çıkıyor → short | 56 / −8 / −0.09 · 43 / −82 / −0.62 | −333 · (2 olay) |
| H2 kalabalık long + ABD satıyor → short | 126 / −24 / −0.44 · 95 / −40 / −0.37 | +260 · +395 |
| H3 rally sonrası kaldıraç temizliği → short | 31 / −37 / −0.28 · 26 / +230 / 0.93 | +81 · −7 |
| H4 kalabalık short + akıllı para long → long | 82 / +9 / 0.15 · 54 / −14 / −0.11 | +103 · +214 |
| H5 kalabalık long, akıllı para değil → short | 143 / −29 / −0.64 · 92 / +19 / 0.17 | −165 · −115 |
Son 6 ayda çalışan örüntüler (H2, H4) önceki 4 yılda çalışmamış; ikisi de zaten CROWD_MA200 ile aynı yönde (örtüşme %100).

## Bölüm B — özellik taraması (son 6 ayın en güçlü 3'ü, geçmişte)
- 7 g ufuk: DVOL yüzdeliği (keşif IC +0.21) → geçmişte IC +0.069, haftalık t 2.06, uç beşte birlik farkı +235 bps → **genelleşiyor**.
  basis z (−0.17) ve funding z (−0.16) → geçmişte işaret tutmuyor.
- 3 g ufuk: DVOL yüzdeliği (+0.10) → geçmişte IC +0.062, t 2.24, +152 bps → **genelleşiyor**. Coinbase primi ve spot CVD tutmuyor.
Okuma: opsiyon piyasası korkusu yüksekken (DVOL 90 g yüzdeliği yüksek) sonraki 3–7 günün getirisi daha yüksek ("korkuyu satın al").
SOL için BTC DVOL kullanıldı. Önceki vol ajanının "korku zirvesinden düşüşte al" kuralı seçimde negatifti; burada doğrusal seviye ilişkisi
ölçüldü, kural değil — ayrı ve önceden kayıtlı bir kural testi gerekir.

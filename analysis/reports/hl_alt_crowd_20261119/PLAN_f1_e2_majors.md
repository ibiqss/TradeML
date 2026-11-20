# F1 + E2 ölçüsü BTC / ETH / SOL'de birleşik kural (PLAN, 2026-11-20)

Sonuçlardan önce yazıldı ve commit edildi. Kullanıcı isteği: F1'in kuralı ile E2'nin kuralını majörlerde birleştirmek, ölçü ham getiri.
Araç `tools/f1_e2_majors.py`, testler `tests/test_f1_e2_majors.py`. Çıktı `raw/f1_e2_majors.json` + `RESULTS_f1_e2_majors.md`.

## Önceden bilinenler (dürüstlük)
- `hl_positions_20261113` S3 (b): bir önceki görüntüde küçük hesapların kalabalık yönündeki net dolar payı ile F1'in ertesi gün sonucu arasında
  ρ +0.11 (sonradan, sekiz ölçüden biri). Bu çalışma o gözleme yakın bir ölçü kullanır → **ikinci bakış**, deneme defterine öyle yazılır.
- O gözlemin ölçüsü (D−1 görüntüsü) canlıda kullanılamaz: arşiv ~35 saat geç yayınlıyor (D−1 00:05 görüntüsü D 11:15'te iner). Burada
  karar günü D için **D−2 görüntüsü** kullanılır (D−1 ~11:00'de iner, D 00:00 kararında bilinir).
- İleri test hijyeni: sonuç tarafı yalnız **2026-10-14'e kadar** (`research_core` F1 defteri orada biter). 2026-10-15 sonrası F1 sonucu ile
  Hyperliquid ölçüsü hiçbir yerde eşlenmez; `PLAN_forward_small_load.md` dokunulmadan kalır.

## Ölçü
- s = (küçük long − küçük short) / (küçük long + küçük short) notional, hesap değeri < 100 k USD, coin'in kendi Hyperliquid piyasası.
- zE = z(s), önceki 60 takvim günü (en az 30), `tools/hl_alt_crowd.py` takvim ızgarasıyla (arşiv boşluğu NaN).
- F1 yönü d = işaret(w), w = `research_core.crowd_targets(coin, 0.75)` (+ = long, yani Binance kalabalığı short). Hyperliquid'in karşıt yönü
  h = −işaret(zE). **Uyum:** h = d ve |zE| ≥ 0.5; **çelişki:** h = −d ve |zE| ≥ 0.5; aksi (ya da zE yok) nötr.

## Varyantlar (üç; BH q üçü üzerinde)
- **C1 KAPI:** çelişkide F1 o gün o coinde işlem yapmaz (w = 0); uyum ve nötrde F1 aynen.
- **C2 BOY:** uyumda w × 1.5, çelişkide w × 0.5, nötrde w.
- **C3 ÜSTÜNE:** F1 aynen + E2 kuralı majörlerin kendisinde yönlü bölüm olarak: |zE| ≥ 1.0 gir, < 0.5 çık, yön −işaret(zE), büyüklük ±0.5
  (F1'in trend karşıtı boyu); ağırlıklar toplanır (w + e). Hedge yok.
- Defter: `f1_fund_oi.book` (research_core F1 defterinin aynısı, maker modeli, coin katsayısı 1/3).

## Pencere ve istatistik
- Değerlendirme günleri: zE'nin ilk tanımlı olduğu günden 2026-10-14'e (yaklaşık 2025-09 → 2026-10; arşiv boşluğunda tüm varyantlar = F1).
- Ölçü: ham toplam getiri farkı (yüzde puan) ve Sharpe farkı; `research_eval.overlay_paired_gain` (tarih eşli blok bootstrap, 2000).
- Yarılar: pencerenin ortadaki tarihi.
- **PAPER-İZLEME (en iyi olası):** Sharpe kazancı P(≤ 0) ≤ 0.10, ham getiri farkı > 0, iki yarıda da Sharpe kazancı ≥ 0, BH q ≤ 0.20.
  Aksi RED. Pencere kısa (~1 yıl, protokolün test dönemi); KABUL bu çalışmadan çıkamaz.
- Betimleyici: uyum / çelişki / nötr gün sayıları ve F1'in her gruptaki ortalama günlük getirisi; coin bazında; en büyük DD.

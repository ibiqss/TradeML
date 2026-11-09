# Plan — kalabalığın davranışı, 3 soru (2026-11-09; sonuçlardan önce yazıldı)

Taban CROWD-F1 (|z24| ≥ 0.75, SMA200 boyutu, 00:00, maker modeli, REAL_USDT_BNB), BTC/ETH/SOL, 2022-03 → 2026-10-14. Eşik ayarı yok. Kod `tools/crowd_behavior.py`, formül testleri `tests/test_crowd_behavior.py`.
Neden 3 soru: 2780 coin-gün, günlük std ~400 bps; grup başına 200 gözlemde fark ancak ~99 bps ise görülür. Hücre çoğaltılmaz. Filtre gün gün değil, epizot başında verilir.

Tanım: epizot = |z24| ≥ 0.75 ve aynı işaretle kesintisiz 00:00 günleri (coin başına).

- **Q1 giriş zamanı.** WAIT: epizotun ilk çözülme gününden (|z24| önceki güne göre düştüğü ilk gün) epizot sonuna kadar tut; öncesinde pozisyon yok. Tek günlük epizotlar işlem görmez. F1 ile karşılaştırılır. Olgu: "erken" (çözülme öncesi) ve "geç" günlerin kontra getirisi.
- **Q2 yığılma kimden.** dz = z24(D) − z24(D − 24 s). Her D için dz, geçmiş log getirilerle (1, 4, 24, 72, 168 s) regresyon; eğitim yalnız D'den önceki günler, son 365 gün, en az 120. Artık × işaret(z24) > 0 ise `own` (fiyatın açıkladığından fazla yığılma), değilse `price`. Etiket epizot başındaki gündür ve epizot boyunca sabittir; eğitim yoksa `missing`, filtre yok.
- **Q3 fiyatın yönü.** Epizot başında son 24 s getirisinin işareti z24 ile aynıysa `with` (fiyat kalabalıkla), değilse `against`.

Q2 ve Q3 kural: yalnız **seçim** döneminde (2022-03 → 2025-10) kontra getirisi yüksek olan grubun epizotları işlem görür; diğer epizotlar düz.

Aşamalar: (1) yalnız seçim dönemi hesaplanır ve kaydedilir; (2) son 11 ay tek sefer açılır, sonra hiçbir tanım değişmez.

Kabul (PAPER-İZLEME; en üst sonuç): tüm dönemde F1'e karşı eşli blok bootstrap P(kazanç ≤ 0) ≤ 0.10, üç soru içinde BH q = 0.20, Sharpe kazancı half1, half2 ve testte ≥ 0. Geçen F1'in yerine geçmez, ayrı kuru hesap olur. Hiçbiri geçmezse bu konu kapanır, yeni alt bölme yapılmaz.

Yorum: bu güçle ancak ~40–70 bps'lik fark kanıtlanabilir; "geçmedi" etkinin olmadığı anlamına gelmez.

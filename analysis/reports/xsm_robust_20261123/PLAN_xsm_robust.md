# XSM parametre sağlamlığı + H + 0.5 × XSM Monte Carlo — ön kayıt (2026-11-23)

Soru: (1) `XSM_7D_K4` (pazar dengelemesi) seçimi aşırı uyum mu? (2) Paper'da 13 / 26 haftada ne görmeyi beklemeliyiz, hangi düşüşte durmalıyız?
Mevcut kanıt (tekrarlanmaz): blok bootstrap P 0.000, rastgele coin kontrolü p 0.002, 2× maliyet 1.37, half / test bölmeleri
(`xsm_full_universe_20261122`); STOP50 dakikalık dolum (`xsm_stops_20261123`). H (DXG) sunucuda paper bacağı olarak koşuyor; canlı bacak G.
Bu çalışma H'nin kendi sağlamlığını yeniden test etmez. Veri: yalnız mevcut `data/snapshots/binance_um_1d_20261122`; indirme yok. DATA_SEEN.

## A. XSM parametre ızgarası (stopsuz, günlük model, tek dolum modeli)
`bas.build_xs_momentum_weights` mevcut seçenekleri: mod {7D, 14D, 7_21} × k {2..8} × dengeleme günü {Pzt..Paz} = **147 yapı**; `simulate_xs_weights`,
taker 5 bps, gerçek funding, SEL0 → END. Yeni sinyal kodu yok.

Birincil testler (önceden sabit):
1. **PBO** (`rc.pbo_cscv`, S = 16, 147 sütun): geçer ≤ 0.25.
2. **Plato:** 7D_K4'ün 7 dengeleme günündeki Sharpe medyanı ≥ 1.0 **ve** 7D Pazar k ∈ {3, 4, 5, 6} Sharpe medyanı ≥ 1.0.
3. **DSR** (`rc.dsr`), deneme sayısı N = 147 + defterdeki XSM satırları; deneme Sharpe std'si ızgaradan: geçer ≥ 0.90.

Betimleyici (karara girmez, ince olduğu baştan biliniyor): yıllık yeniden seçimli walk-forward (her yıl başı, o güne kadarki genişleyen pencerede
en iyi Sharpe'lı yapı → sonraki yıl; ilk seçim 2023-01-01) vs sabit 7D_K4; `rc.cpcv_select` (10 kat, 2 test) yol Sharpe'ları; ızgara ısı haritası.

Sonuç → ağırlık: 3 / 3 geçerse paper başarılıysa XSM 1.0'a çıkabilir. Herhangi biri kalırsa XSM **0.5'te sınırlı** kalır (1.0'a geçilmez).
PBO > 0.50 ise XSM paper'da sıfır ağırlıkla izlenir (yalnız kayıt). Paper iptal edilmez; paper zaten ileri testtir.

## B. Monte Carlo (paper kararı için)
Seri: H (`stack_daily.csv`) ve XSM_STOP50_M1 (`xsm_stops_daily.csv`), aynı günler, ortak durağan blok bootstrap (ortalama blok 14 gün),
10 000 yol, ufuk 91 ve 182 gün. Portföy H + 0.5 × XSM; ayrıca XSM kolu (0.5 × XSM) tek başına.
Raporlanan: P(getiri < 0), %5 / %50 / %95 getiri, en büyük düşüş dağılımı (%50 / %95 / %99). Üç senaryo: XSM gerçek ortalama; XSM ortalaması
yarıya; XSM ortalaması sıfır (H değişmez).

Kural (önceden): **durdurma eşikleri Sharpe'a değil düşüşe bağlanır.**
- XSM kolu durur: 182 günlük gerçek-ortalama senaryosunda XSM kolu düşüşünün %99 değeri (5 puana yuvarlanır) aşılırsa.
- Portföy alarmı: H + 0.5 × XSM düşüşü aynı yöntemle %99 değerini aşarsa → kullanıcıya rapor, otomatik işlem yok.
- `rc.min_trl` ile XSM'in Sharpe > 0 için %95 güvene ulaşması gereken gün sayısı yazılır (paper süresi bununla kıyaslanır).
- Ek şok (bootstrap yeni kuyruk üretemez): tek short bacak gün içinde 4 kat → STOP50 tetik + ölçülen p90 kayma (316 bps); bacak ağırlığı
  geçmişteki en büyük tek coin |ağırlığı| ile, portföy etkisi puan olarak.

## Araç ve çıktı
`tools/xsm_robust.py` (+ `tests/test_xsm_robust.py`); `RESULTS_xsm_robust.md`, `raw/xsm_robust.json`, `raw/grid_daily.parquet`.
Defter: `XSM_GRID_PBO` (posthoc, ROBUSTNESS). Ardından paper planı: `PAPER_PLAN_H_XSM.md` (eşikleri buradan alır).

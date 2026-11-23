# XSM aile ortalaması + oynaklık ölçekleme (Barroso & Santa-Clara 2015) — ön kayıt (2026-11-23)

Bu plan sonuçlardan önce yazıldı ve commit edildi. **DATA_SEEN**: XSM ızgarası (`xsm_robust_20261123`) ve teşhis (`xsm_diag_20261123`,
momentum çöküşü tablosu) görüldü. Tek deneme; parametre taraması yok. Hüküm en fazla **PAPER-İZLEME**.

## Neden
Teşhis: 147 ayar birbirinden ayırt edilemiyor (seçim gürültü), kayıplar trend dönüşü günlerinde yoğun (momentum çöküşü). Literatürdeki
standart çözüm, momentum getirisini kendi geçmiş oynaklığıyla ölçeklemek: oynaklık yüksekken (çöküş öncesi / sırası) küçül, sakinken normal.
Kural bizim veriden türetilmedi; parametreler makaledeki gibi.

## Taban (E)
`xsm_robust_20261123/raw/grid_daily.parquet` içindeki 147 yapının eşit ağırlıklı günlük net ortalaması (tahakkuk günü). Seçim yok.

## Aday (S): oynaklık ölçekli E
- Ölçek her Pazar 00:00 UTC'de güncellenir, bir hafta sabit kalır: `s = σ_hedef / σ_126`. `σ_126`, E'nin o güne kadarki son 126 günlük
  günlük getirilerinin std'si (yalnız geçmiş, o günün getirisi dahil değil). İlk 126 gün s = 1.
- `σ_hedef` = E'nin seçim dönemi (SEL0 → SEL1) günlük std'si. Sharpe ölçekten bağımsızdır; bu sabit yalnız boyut düzeyini belirler.
- Sınır: 0 ≤ s ≤ 2.
- Ek maliyet: ölçek değişiminde |Δs| × brüt 1.0 × taker 5 bps.

## Karar kapıları (önceden sabit)
1. `research_eval.overlay_paired_gain(E, S)`: Sharpe kazancı > 0 ve `P(kazanç ≤ 0) ≤ 0.10`.
2. Kazanç half1, half2, test dönemlerinin her birinde ≥ 0.
3. 2× ek maliyette (10 bps) kazanç > 0.
Hepsi geçerse **PAPER-İZLEME**, aksi halde **RED** ve XSM araştırması kapanır. Defter: `XSM_ENS_VOLSCALE`, bayraklar `DATA_SEEN`, `POSTHOC_FIX`.

## Betimleyici (karara girmez)
- Aynı oynaklığa eşitlenmiş E ve S için toplam getiri, MaxDD, en kötü ay, yıllık Sharpe.
- Teşhisteki "düşüş sonrası yükseliş günü" ve "yükseliş sonrası düşüş günü" kovalarında E ve S ortalaması.
- s'nin zaman içindeki dağılımı (ortalama, %10 / %90).
- H + 0.5 × S (`xsm_full_universe_20261122/raw/stack_daily.csv` içindeki H ile, gün hizasına dikkat ederek) yalnız rapor.

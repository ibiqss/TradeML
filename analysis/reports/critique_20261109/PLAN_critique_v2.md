# Plan v2 — 7 önerinin metne birebir uygulanması (2026-11-09; ilk koşunun sonuçları görüldükten sonra yazıldı)

Neden: ilk koşu (PLAN_critique.md) önerileri kısmen uyguladı. Eksikler: F2'de z seviyesi sabit değildi; F4'te beta dengesi yoktu ve kendi ölçeklememi ekledim; F5'te SMA boyutu kaldı (öneri q = 1); F6'da 1/3/7/14 gün sabit tutma yoktu; F7'de dört durum ve mutlak "long ağırlıklı" tanımı yoktu; varyant başına coin, taraf, işlem başı bps, funding, beta, 20/40 bps kırılımı ve walk-forward yoktu.
Durum: veri görüldü, ilk koşu sonuçları biliniyor. Bu çalışma en fazla PAPER-İZLEME adayı üretir.

Varyantlar (19, tek aile; kod `tools/crowd_critique_v2.py`, formül testleri `tests/test_critique_formulas.py`):
- F2 (Δz24 = z24(t) − z24(t − 24 s); yığılma = Δz24 ile z24 aynı işaret): F2_PILE, F2_UNWIND (yalnız o grup), F2_WF (her yıl o yıldan önceki veride iyi olan grup; 2022 filtresiz).
- F3: LOG, z = ln(LongAccounts / ShortAccounts) üzerinden 90 gün z, 24 s ortalama.
- F4 (z_rel,i = z24_i − ortalama(z24)): REL_RAW (0.75, ölçekleme yok), REL_SCALED (önceki 365 güne göre z24 dağılımına ölçekli), REL_NEUTRAL (ağırlıktan günlük ortalama çıkar), REL_BETA (w − λβ, λ = Σwβ / Σβ²; β = üç coin eşit ağırlıklı piyasaya 60 gün beta, en az 30).
- F5 (w_i ∝ q / σ_i, σ 30 gün): VOL_Q1 (q = 1, SMA boyutu yok), VOL_SMA (SMA boyutu kalır). Ağırlıklar coinler arası ortalama 1 olacak şekilde normalize; toplam |w|/3 ≤ 1.
- F6: HYST (0.75 / 0.30), HOLD_3, HOLD_7, HOLD_14 (sinyalde gir, N gün sabit, sonra yeniden karar). HOLD_1 = F1 olmalı (kontrol).
- F7 (büyük hesap = sum_toptrader_long_short_ratio, 24 s ortalama; eksik gün filtresiz): TOPZ_SAME, TOPZ_DIV (z işareti), TOPABS_SAME, TOPABS_DIV (oran > 1 long ağırlıklı), TOPZ_WF.

Olgular: F2 dört durum × |z24| seviyesi [0.75, 1), [1, 1.5), ≥ 1.5; F7 dört durum (kalabalık long/short × büyük hesap long/short ağırlıklı). Kontra yönde sonraki 24 s bps, gün kümeli t.

Her varyant için: Sharpe (tüm, half1, half2, test, yıl yıl), yıllık, DD, coin ve taraf Sharpe'ı, işlem sayısı, işlem başı net bps (toplam net / girişe açılan nominal), fiyat / funding / maliyet, BTC betası, taker 20 ve 40 bps Sharpe.
Kural değişmedi: F1'e karşı P(kazanç ≤ 0) ≤ 0.10, 19 varyantta BH q = 0.20, half1 / half2 / test kazancı ≥ 0.

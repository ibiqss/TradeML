# K2 ve C4 için çıkış politikaları — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/exit_policy_study.py`. Girişler sabit: K2 (0.5, 0.5, 12, 72) `tools/playbook_param_wf.py`,
C4 (1.5, 0.5, 0, 72) `tools/cvd_oi_wf.py`; giriş listesi 72 saatlik temel simülasyondan alınır ve tüm politikalarda aynıdır
(daha kısa çıkış yeni giriş eklemez). Başlangıç stopu girişteki son 24h ucu (LONG dip / SHORT zirve), tüm politikalarda geçerli.
Saatlik mumlarla yol: stop ve hedef aynı mumda vurulursa stop sayılır; stop/hedef açılışta aşılmışsa açılış fiyatı.
Net = yön × getiri − 20 bps − yön × funding. R = |giriş/stop − 1|.

## Betimleme (ayar yok)
Her işlem için 120 saatlik yol: en yüksek lehte hareket (MFE) ve zamanı, en büyük aleyhte hareket (MAE) ve zamanı;
zirve zamanının dağılımı ve 72. saatteki getirinin MFE'ye oranı (verilen geri).

## Politikalar (17)
FIXED_H: H ∈ {12, 24, 48, 72}. TARGET_R: kâr al R ∈ {1, 1.5, 2, 3}, en çok 72h. TRAIL: stop, son L ∈ {6, 12, 24} saatin dibine
(SHORT: zirvesine) yalnız lehte yönde taşınır, en çok 72h. TIME_STOP: T ∈ {6, 12, 24} saatte +0.5R'ye ulaşılmadıysa T. saat
kapanışında çık, yoksa 72h. MECHANISM: OI 24h z ≤ θ, θ ∈ {−0.5, −1, −1.5} olduğu ilk saat kapanışında çık, en çok 72h.

## Seçim ve test
Her playbook için ayrı: eğitim (2022-03 → 2024-07) net ortalaması en yüksek politika seçilir. Test (2024-07 → 2026-10):
GEÇTİ = seçilen politikanın test net ortalaması > 0 ve > FIXED_H 72 test net ortalaması. Ayrıca tüm 17 politikanın test sonuçları raporlanır.

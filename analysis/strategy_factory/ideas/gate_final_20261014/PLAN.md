# Kapı sistemi son refaktör — karşılaştırmalı test ön kaydı (2026-10-14, sonuçlardan önce)

Kapsam yalnız istatistiksel kapılar. Alpha stratejilerine, parametrelere, canlı sisteme dokunulmaz. Kapı kuralları yalnız SENTETİK veride
karşılaştırılır; görülmüş gerçek OOS sonuçlarına bakılarak hiçbir eşik seçilmez. Araç: `tools/gate_final_study.py`, tohum 20261014.

## Kod değişiklikleri (bu ön kayıttan önce yapıldı, sentetik sonuç görülmeden)
- `staged_gates.validation_status`: VALIDATION_FAILED yalnız anlamlı negatif kanıtta (birleşik z ≤ −1). Önceki sürüm ortalama ≤ 0 olan
  her adayı da reddediyordu (gerçek Sharpe 1 adayların %13'ü). `newey_west_se`, `cluster_se`, `sequential_boundaries`
  (O'Brien-Fleming / Pocock, deterministik Monte Carlo), `sequential_confirmation`, `stage_candidates`, `staged_hook`.
- `trial_registry`: kayıt yolu ortam değişkeni, `AlphaLedger` (kampanya k'ya en çok 0.05·6/(π²k²); toplam ≤ 0.05; yeni kampanya bütçeyi sıfırlayamaz).
- 7 araç (`crowd_5m`, `indicator_sweep`, `intraday_atlas`, `combo_context_study`, `lessons40`, `playbook_param_wf`, `playbook2_wf`) ortak
  `staged_hook` ile bağlandı: legacy varsayılan, staged modda ayrı `<ad>_staged.json` ve deneme kaydı; legacy çıktı dosyası değişmez.

## Simülasyon
Gerçek BTC/ETH/SOL günlük getiri + funding; ileri veri 20 günlük blok bootstrap; sentetik AR(1) sinyal (φ 0.9), karşıt kural; enjeksiyon
δ (Sharpe 0.5/1.0/1.5/2.0 → 11.55/19.60/26.79/34.74 bps/gün). Eşli tohum: her kampanyada bütün boru hatları aynı veride değerlendirilir.
Aile içi 24 hücre ızgara + plateau (önceki gibi). Null aileler arasında ortak bileşen (ρ) ile korelasyon; gerçek aileler bağımsız.

Aday istatistikleri: seçim penceresi ortalama, iid ve Newey-West (5 gecikme) SE; doğrulama = test penceresinin 3 kronolojik katı, kat başı
NW SE (walk-forward, katlar arası örtüşme yok); komşu hücre test ortalamaları; 1.5× maliyetle test ortalaması; ileri seri 1/2/3 yıl.

Boru hatları (aynı veride):
- ESKİ: seçim t ≥ τ ve test > 0 (τ = 2 asıl; eşleşmiş FWER için τ ∈ {2, 2.5, 3, 3.5, 4, 4.5}). İleri veri kullanmaz.
- ESKİ+TEYİT: eski kapıdan geçenler seçim t'ye göre sıralanır → aynı teyit politikası (eşit ufuk ve yuva).
- YENİ: keşif (sıralama kuralı: alt sınır = ortalama − 1·NW SE; karşılaştırma için z ve ham ortalama) → en iyi 5 doğrulamaya →
  doğrulama "başarısız değil" (ana) veya "SUPPORTED" (katı) → teyit.
- Teyit politikaları (kampanya FWER α = 0.05): 1 / 2 / 5 yuva Bonferroni sabit ufuk 1/2/3 yıl; 2 yuva Holm; 2 yuva sıralı O'Brien-Fleming
  ve Pocock (bakışlar 1, 2, 3 yıl). α ∈ {0.01, 0.05, 0.10} ile güç-hata eğrisi.

Senaryolar: (a) 20 aile, gerçek sayısı {0, 1, 3} (Sharpe 1.0), null korelasyonu ρ 0.5; ayrıca 1 gerçek ve ρ 0; 300 kampanya.
(b) 180 denemelik kampanya: tek hücreli adaylar (ızgara yok), gerçek {0, 1, 3}, ρ 0.5; 300 kampanya.
(c) Tek aile eğrileri: Sharpe {0, 0.5, 1.0, 1.5, 2.0}, 1000 çekiliş (keşif tutma, doğrulama yanlış red, teyit gücü, MDE).
(d) Nadir olay aileleri: coinler arası ortak şokla kümelenen olaylar (~45 olay); kenar {0, 50, 100, 200, 400} bps; küme-robust ve naif SE;
eski sayım/BH kapıları; 1000 çekiliş.

Ölçüler: keşif tutma (recall), ilk K içinde gerçek (K 1/3/5/10), doğrulama yanlış red oranı, teyit doğru pozitif oranı, kampanya FWER ve FDR
(Wilson / normal %95 GA), MDE (%80 güç), etkin bağımsız örneklem (NW ile n·(SE_iid/SE_NW)², olaylarda küme sayısı), çalışma süresi.

Karşılaştırma kuralları: eşit veri ufku, eşit yuva bütçesi, eşleşmiş yanlış pozitif; yalnız keşif tutmanın artmasına dayanan iyileşme iddiası yok.

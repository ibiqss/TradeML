# Keşif kapısı refaktörü — ön kayıt (2026-10-14, simülasyon sonuçlarından önce)

Dal: `research/gate-refactor-20261014`. Canlı/shadow mantığına dokunulmaz; mevcut strateji parametreleri ve eski sonuç dosyaları değişmez.
Kod: `research/validation/staged_gates.py` (aşamalı kapılar, `TRADEBOTU_GATE_MODE` = legacy varsayılan | staged),
`research/validation/trial_registry.py` (ekleme-yalnız deneme kaydı, kirli pencere listesi, kampanya bütçesi),
`tools/intraday_engine.works/classify` (bayrakla), `tools/gate_audit.py` (Faz 1), `tools/gate_power_study.py` (Faz 2 ve 6).

## Simülasyon (tools/gate_power_study.py, tohum 20261014)
Veri: gerçek günlük getiri ve funding (BTC/ETH/SOL, 2022-03-01 → 2026-10-11; oynaklık kümelenmesi ve coinler arası bağımlılık korunur).
İleri (forward) veri: gerçek getiri matrisinin 20 günlük blok bootstrap'ı (3 coin birlikte), 1/2/3 yıl.

Günlük aile: coin başı AR(1) (φ 0.9) sentetik özellik; doğru kural karşıt k 0.5 L 1; enjeksiyon δ (E4 kalibrasyonu: Sharpe 0.5 → 11.55,
1.0 → 19.60, 1.5 → 26.79, 2.0 → 34.74 bps/gün); 24 hücre ızgara, plateau seçimi; Sharpe ∈ {0, 0.5, 1.0, 1.5, 2.0}, 1000 çekiliş.
- ESKİ keşif: seçim t ≥ 2. ESKİ tam: + test toplamı > 0.
- YENİ keşif: `discovery_status` (seçim günlük ortalama/SE, z ≥ 1.0, net > 0; maliyet stresi bilgi).
- YENİ doğrulama: `validation_status` (test penceresi iki kat; komşu hücre test ortalamalarının medyanı; 1.5× maliyetle test ortalaması).
- YENİ teyit: dondurulmuş hücre, 2 yıllık görülmemiş ileri veri, tek yönlü, α = 0.05 / yuva sayısı.
- YENİ tam = keşif DISCOVERED ∧ doğrulama SUPPORTED ∧ teyit CONFIRMED; ayrıca doğrulama başarısız değil (SUPPORTED veya INCONCLUSIVE) varyantı.
- Negatif kontroller: Sharpe 0 (saf null) ve karıştırılmış etiket (Sharpe 1.0 enjeksiyonu, zincir 200–800 gün kaydırılmış özelliği görür).
- Kampanya: 20 aile (2 gerçek Sharpe 1.0 + 18 null; ayrıca 20 null), 500 kampanya. ESKİ: tam kuralı geçen her aile kabul.
  YENİ: keşif → en iyi 5 alt sınır doğrulamaya → SUPPORTED olanlardan z'ye göre en iyi 2 teyide (α 0.025) → teyit. Ölçüler: FWER, FDR, doğru keşif oranı, aşama başına kalan aday.
- Örneklem uzunluğu duyarlılığı: teyit ileri verisi 1 / 2 / 3 yıl.

Olay ailesi: coin başı iid olay skoru, doğru kural > 2.37 eşik 3 gün tutma (~44 olay), kenar ∈ {0, 10, 20, 40, 100, 200, 400} bps/olay, 1000 çekiliş;
ızgara eşik {2.0, 2.37, 2.75} × tutma {1, 3} gün.
- ESKİ: combo_context A kuralı (BH q ≤ 0.10 6 hücrede, t > 0, iki yarıda ≥ 15 olay ve net > 0); ayrıca "≥ 100 işlem".
- YENİ keşif: doğru hücrede `discovery_status` (etkin n = farklı olay günü kümeleri, küme-robust SE); "korunan" = DISCOVERED veya UNDERPOWERED.
- YENİ teyit: 2 yıl ileri veri (yeni olaylar), tek yönlü α 0.05.

Başarı ölçütleri (sonuçtan önce): (1) Sharpe 0.5–1.5'te YENİ keşif gücü ESKİ keşiften belirgin yüksek; (2) YENİ tam zincirin kampanya FWER'i ≤ 0.05
(ESKİ'nin %43 civarı); (3) olay ailesinde güçlü kenarlar yalnız sayım kapısı yüzünden elenmiyor; (4) legacy modda eski davranış birebir (testler).
Daha fazla adayın keşfi geçmesi daha fazla doğrulanmış alpha demek değildir; nihai kabul yalnız teyit aşamasıdır.

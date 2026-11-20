# ETF akışı F1 katmanı olarak — "kalabalığın yanında gerçek para var mı" (PLAN, 2026-11-20)

Sonuçlardan önce yazıldı ve commit edildi. Araç `tools/f1_etf.py`, testler `tests/test_f1_etf.py`; çıktı `raw/f1_etf.json` + `RESULTS_f1_etf.md`.
Bağlam: `NOTE_f1_gaps.md`. Coinbase primi ve spot−vadeli akışı F1 bağlamında daha önce soruldu (boş / küçük / zararlı); ETF akışı yalnız
tek başına yön sinyali olarak denendi (agent_flow F3, new_data N4, forced_flow Z2). Bu bileşenler test dönemi dahil daha önce görüldüğü için
**posthoc** işaretlenir; en iyi olası hüküm PAPER-İZLEME.

## Mekanizma
F1 kalabalığın yanıldığına bahse girer. Kalabalık, yanında gerçek (kurumsal, spot) para olduğunda haklı çıkabilir: kalabalık long iken ETF'ler
net alıyorsa ya da kalabalık short iken ETF'ler net satıyorsa F1'in zayıf olması beklenir.

## Veri ve zaman
- `data/snapshots/newdata_20261012/etf/{bitcoin,ethereum}_flows_table.json` (Farside), `agent_flow_cache.etf_daily`: ABD günü D'nin akışı D+1
  13:00 UTC'den itibaren bilinir; en fazla 4 gün bayat. BTC 2024-01-11+, ETH 2024-07-23+, son bilinen 2026-10-10. SOL'da ETF yok → SOL çarpanı 1.
- E5 = son 5 raporlanmış günün net akış toplamı; zE = (E5 − önceki 60 değerin ortalaması) / std (en az 30), raporlanan gün serisinde.
- Karar günü D (00:00 UTC) için D'de bilinen son zE.

## Ön kontrol (getiri görmeden yapıldı, 2026-11-20)
F1 coin-günlerinde (ETF dönemi) işaret durumları: BTC 511 gün — ETF F1 tarafında %87, kalabalık tarafında %13; ETH 411 gün — %72 / %28.
|zE| ≥ 0.5 eşiğinde "kalabalık tarafında" BTC %5'e düşüyor. Bu yüzden eşik yok, yalnız işaret kullanılır. Durumlar dengesiz olduğundan simetrik
×1.5 / ×0.5 brütü değiştirir; kural tek taraflıdır.

## Kurallar
- **P (birincil):** ETF akışı kalabalık tarafında (işaret(zE) = kalabalık yönü = −işaret(w)) → F1 o coin-gün ×0.5; aksi ×1.
- **S1:** aynı kural, zE yerine fiyattan arındırılmış ETF akışı: zE'nin son 7 günlük getiriye (aynı coin) nedensel kayan regresyonu (önceki 120
  raporlanan gün, en az 60) artığı.
- **Fiyat ikizi (kıyas, sayılmaz):** son 7 günlük getiri kalabalık yönünde (fiyat kalabalığa hak vermiş) → ×0.5.
- Defter: `f1_fund_oi.book` (research_core F1 defteri, maker, coin katsayısı 1/3). Taban F1 (eşik 0.75).

## İstatistik ve karar
- Pencere: 2024-01-12 → 2026-10-10. Alt dönemler: A 2024-01-12 → 2025-10-31, B (protokol testi) 2025-11-01 → 2026-10-10.
- `research_eval.overlay_paired_gain` (tarih eşli blok bootstrap) tüm pencerede; Sharpe kazancı A ve B'de ayrı.
- **PAPER-İZLEME:** P(Sharpe kazancı ≤ 0) ≤ 0.10, A ve B'de kazanç ≥ 0, kazanç > fiyat ikizinin kazancı, BH q (P, S1) ≤ 0.20. Aksi RED.
- Brüt eşitlenmiş satır: varyant, F1 ile aynı ortalama brüte ölçeklenip yeniden raporlanır (kazanç düşük pozisyondan gelmesin).
- Betimleyici: F1'in durumlara göre ortalama günlük getirisi (coin başına); ETF ile 7 günlük getiri ilişkisi; G boyutlamasıyla ham getiri / DD.

# CROWD pozisyonu içinde likidasyonla yönetim: inat → ekle, teslimiyet → kâr al — ön kayıt (2026-10-19, sonuçlardan önce)

Dış metin: "Likidasyonu CROWD'un anatomisi olarak kullan: sıkışma başladı ama kalabalık inat ediyorsa sürüyor; likidasyon iğnesi + OI çöküşü + oran nötre
çakıldıysa sıkışma bitti." Önceki bulgular (görüldü): C1'in CROWD ile aynı yönlü kısmı +65 bps; akıllı çıkışlarda "kalabalık daha aşırı" çıkışı zararlı;
LQ2 (24 s pay ile boyut) TEST'te başarısız. Araç `tools/crowd_liq_manage.py`. Temel: CROWD-F1 (eşik 0.75), gerçek ücret, 16 ay (KURMA 2025-06-28 → 2026-02-28,
TEST 2026-03-01 → 2026-10-14). Olay: kalabalığın tarafında LQ1b tasfiyesi (kalabalık long ise long tasfiyesi + ≤ −1.5σ saat; kalabalık short ise ayna) —
yani fiyat bizim lehimize, kalabalık ezilmeye başladı. Olay barı kapanışında karar; değişiklik o andan günün kalanına (ertesi 00:00 CROWD kararına) kadar.
- L-ADD: olay + kalabalık saatlik z hâlâ kalabalık yönünde |z| ≥ 0.5 (inat) → pozisyon × 1.5.
- L-EXIT: olay + olay saatinde OI (kontrat) log değişim z ≤ −1 + kalabalık saatlik z nötr ya da ters (kalabalık yönünde z < 0.25) → pozisyon 0 (kâr al).
Maliyet: ek / kapatılan kısım taker 5.5 bps / taraf. Karşılaştırma CROWD-F1'e göre; L-ADD risk ekler → KURMA oynaklığına eşitlenir.
Kabul (her biri): Sharpe ≥ CROWD-F1 + 0.05 hem KURMA hem TEST. Kabul = paper adayı (16 ay).

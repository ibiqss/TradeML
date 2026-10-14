# Forward teyit ön kaydı — CROWD_MA200, EW sepet, K2+C4 (2026-10-14, hiçbir forward gözlemden önce)

Bu belge mevcut üç forward kilidini (FORWARD_PLAN.md'ler) staged kapının **teyit** aşamasına bağlar. Kurallar, parametreler ve kod
değişmez; yalnız teyit istatistiği ve hata bütçesi önceden sabitlenir. 2026-10-14 öncesine ait hiçbir sonuç (seçim, test, son 11 ay,
deneme koşuları) teyit sayılmaz. `config/pipeline_freeze.json` değişmez; teyit, emir veya canlı izin anlamına gelmez.

## Dondurulmuş adaylar
| aday | kural etiketi (commit) | forward defteri | başlangıç |
|---|---|---|---|
| CROWD_MA200 | crowd-forward-source-20261014 (6b27891e) | crowd_forward_20261014/decisions.jsonl | 2026-10-14T00:00Z |
| EW sepet (CROWD_MA200 + TOP_FOLLOW + TREND_LONG) | basket-forward-source-20261014 (3bcad9e2) | basket_forward_20261014/decisions.jsonl | 2026-10-14T00:00Z |
| K2+C4 ortak (K2 168s, C4 72s) | k2c4-forward-source-v2-20261014 (30909227) | k2c4_forward_20261013/decisions.jsonl | 2026-10-14T00:00Z |
Defterler yalnız etiketlerin worktree'sinden, her veri yenilemesinden sonra, yalnız ekleyerek yazılır (FORWARD_PLAN.md komutları).

## Teyit istatistiği (research/validation/staged_gates.confirmation_status)
- CROWD_MA200 ve EW sepet: forward defterinden günlük net getiri (10 bps/taraf + funding); ortalama / Newey-West SE (5 gecikme);
  tek yönlü H0: ortalama ≤ 0.
- K2+C4: tamamlanmış işlemlerin net getirisi (20 bps gidiş-dönüş + funding); tutma pencereleri çakışan işlemler tek küme
  (interval_clusters), küme-robust SE; tek yönlü H0: ortalama ≤ 0; bir bakışta < 10 tamamlanmış işlem → INSUFFICIENT_EVIDENCE (alfa harcanmaz).
- Bakışlar: 2027-10-14, 2028-10-14, 2029-10-14 (her biri o güne kadarki bütün forward veriyle). Planlanan son bakış 2029-10-14.
- Bakış başına aday başına α = 0.01, o takvim yılının havuzundan (AlphaLedger, policy per_period, 0.05/UTC yılı):
  bir yılda en çok 3 × 0.01 = 0.03; 0.02 yeni araştırma kampanyalarına ayrılmıştır.
- Garanti: her takvim yılı içinde bu üç aday ve aynı yılın diğer teyitleri için herhangi bir yanlış teyit olasılığı ≤ 0.05.
  Yıllar boyunca global bir FWER garantisi YOKTUR (her yıl yeni bakış = yeni test).
- Sonuç: FORWARD_CONFIRMED (z ≥ Φ⁻¹(0.99) = 2.326), FORWARD_FAILED (anlamlı negatif veya son bakışta ortalama ≤ 0),
  aksi INSUFFICIENT_EVIDENCE. FORWARD_PLAN.md'lerdeki düşüş eşikli erken durdurmalar operasyonel kuraldır, teyit değildir.
- Sepet CROWD_MA200'ü içerdiği için iki test korelasyonludur; Bonferroni bu durumda da geçerlidir.

## Kayıt
AlphaLedger kampanyası `forward_confirmation_2026` (ön kayıt kimliği: bu dosyanın SHA-256'sı) ve trial registry'de üç aday
`stage=confirmation_preregistered` olarak yazılır. Hiçbir alfa bugün harcanmaz.

# C3D geniş evren — spot–perp akış ayrışması 20 büyük coinde — ön kayıt (2026-11-24, sonuçlardan önce)

Kaynak: `crowd_risk_20261015/RESULTS_spot_whales_c3.md`. C3D (24 saat, 1 gün tutma) BTC/ETH/SOL'de ön kayıtlı KABUL aldı (seçim 0.71,
son 11 ay 1.66, kaydırma p 0.004, CROWD korelasyonu −0.01). Ama yalnız 37 olaydı ve kazancın %86'sı 5 olaydan geliyordu. H'ye katkısı
kanıtlanamadı (+0.07, P 0.41). Soru: **aynı kural, hiç değiştirilmeden, BTC/ETH/SOL dışındaki 20 büyük coinde çalışıyor mu?** Coin boyutunda
örneklem dışı. Bu coinlerde C3D hiç hesaplanmadı. DATA_SEEN yalnız BTC/ETH/SOL için geçerli.

## Kural (donuk, `tools/spot_whales_c3.py` C3D_SC_N24 / H1)
- Gün d 00:00 UTC'de, spot ve perp için ayrı ayrı akış = (taker alış quote − taker satış quote) / quote hacim. Kaynak: d − 1'de açılan
  1d mum, `2 × taker_buy_quote − quote`; önceki çalışmada aggTrades ile z korelasyonu 1.000.
- z = 90 günlük kayan z (en az 60 gün, cari gün dahil; `z90`).
- d = işaret(spot z). Spot z·d ≥ 1 **ve** perp z·d ≤ −1 ise d yönünde 1 gün tutulur; değilse pozisyon yok.
- Portföy = coinlerin günlük netlerinin eşit ortalaması (coin başı tam ağırlık / N). Taker 5 bps/taraf (REAL_USDT_BNB), gerçek funding.
  Pozisyondayken perp verisi biterse %1 delist cezası.

## Evren (performanstan bağımsız, nedensel)
Her yıl 1 Ocak'ta (2022 için 2022-03-01'de): önceki 90 günün medyan perp quote hacmine göre ilk 20 Binance USDT perp. En az 90 gün
geçmiş, aynı baz coinin spot USDT çifti o tarihte işlemde (1000X perp → X spot). Hariç: BTC, ETH, SOL, stabil coinler (USDC, BUSD, TUSD,
FDUSD, USDP, DAI), PAXG, XAUT. Liste yıl boyunca sabit; delist olan coin listede kalır (veri bitince işlem yok).

## Veri
Binance Vision aylık 1d klines, spot ve USDⓈ-M, 2021-09 → 2026-10 (S3 aynası), tüm yıllık listelerin birleşimi →
`data/snapshots/c3d_wide_20261124/` (sha256 manifest). Funding: `data/snapshots/binance_um_1d_20261122`.

## Kapılar (birincil: C3D_WIDE20, dönem SEL0 → END)
1. `research_eval.Ctx.evaluate_series` (p ≤ 0.10, BH, half1 / half2 / test ≥ 0, işlem ≥ 30; işlem = coin-olay sayısı).
2. Dairesel kaydırma: yalnız spot özelliği ≥ 90 gün kaydırılır, 500 çekiliş, seçim dönemi Sharpe, p ≤ 0.05.
3. Eşik platosu: spot ∈ {0.75, 1, 1.25} × perp ∈ {0.75, 1, 1.25} (9 hücre), seçim Sharpe medyanı > 0 ve ≥ 0.5 × birincil.
4. Yoğunlaşma: en iyi 5 coin-olay çıkarılınca toplam getiri > 0.
5. Bağımsızlık: F1 ve H ile günlük korelasyon ≤ 0.3.

Hepsi geçerse **PAPER-İZLEME** (kaydedici ayrı adım, kullanıcı onayıyla). Biri kalırsa **RED**.

**Portföy (yalnız PAPER-İZLEME ise karar):** H + λ × C3D. λ, C3D'nin seçim dönemi oynaklığını H'ninkinin yarısına eşitleyecek şekilde
yalnız seçim döneminden hesaplanır. `overlay_paired_gain` kazancı > 0 ve P ≤ 0.20 ise kol adayı; değilse yalnız bağımsız paper kaydı.

## Betimleyici (karara girmez)
BTC/ETH/SOL + 20 (23 coin) birleşik; coin başı ve yıllık Sharpe; olay sayısı / isabet / olay başı bps; 2 × maliyet; uzun / kısa ayrımı.

## Araç ve çıktı
`tools/c3d_wide_data.py`, `tools/c3d_wide.py` (+ `tests/test_c3d_wide.py`; C3D sinyali BTC/ETH/SOL'de eski aracın serisiyle eşleşmeli).
`RESULTS_c3d_wide.md`, `raw/c3d_wide.json`, `raw/c3d_wide_daily.csv`. Defter: `C3D_WIDE20` (posthoc değil, coin boyutunda örneklem dışı).

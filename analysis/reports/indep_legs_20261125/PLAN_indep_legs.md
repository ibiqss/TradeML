# Bağımsız bacaklar 1–3: Kore primi, Coinbase primi, DefiLlama ücret / gelir / TVL — ön kayıt (2026-11-25, sinyal verisi indirilmeden)

Kaynak: [veri envanteri, bölüm D](../data_sources_20261125/INVENTORY.md). Üçü de **kendi pozisyonunu açan** kesitsel, piyasa nötr bacaklar; F1 katmanı değil.
Bu aile için daha önce sinyal verisi indirilmedi. Yalnız API'lerin cevap verdiği yoklandı.

## Ortak kitap (üç bacak aynı çekirdek: `tools/indep_legs.py`)
- Evren: Binance USDT perp, o gün işlemde ve `binance_alts_study.eligible_mask` (30 gün medyan hacim ≥ 10M $), BTC ve stablecoinler hariç,
  ayrıca bacağın sinyali o gün mevcut. Panel `xsm_full_universe.load_panel` (delist dahil `binance_um_1d_20261122`).
- Ağırlık: `xsm_robust.weights` (haftalık, en yüksek K long, en düşük K short, taraf başı 1 / (2K), brüt 1). Kopyalanmaz, içe aktarılır.
  Gün seçimi yapılmaz: **7 haftanın günü alt kitabının ortalaması** (XSM_ENS dersi).
- **Gecikme:** d günü 00:00'da hesaplanan sinyal, ağırlığa d + 1 günü 00:00'da girer (bir gün). Aynı kapanışla hem sinyal hem giriş yok.
  DefiLlama için sinyal yalnız d − 2 ve öncesi tarihli veriyi kullanır (geriye dönük doldurulan veri; nokta-zaman değil).
- Getiri: d → d + 1 perp getirisi, gerçek funding, delist cezası `bas.DELIST_PENALTY`. Maliyet: |Δw| × coinin ölçülen taraf başı maliyeti
  (`gaps_20261123`, önceki 30 gün medyan hacim: < 10M 11.3, 10–30M 8.5, 30–100M 8.0, > 100M 6.7 bps). Devir (turnover) raporlanır.

## Bacak 1 — XPREM_KR (Upbit KRW)
- Göreli prim (kur gerekmez): rp_i(d) = log(Upbit_i / Upbit_BTC) − log(m_i · Binance_i / Binance_BTC). Kapanışlar d 00:00 UTC (Upbit günlük
  mumu 00:00 UTC'de kapanır). m_i = 1, 1000 ya da 1 000 000 (`1000X` perp).
- Sinyal: rp'nin S günlük ortalaması, coinin kendi geçmişine göre z (90 gün, en az 60). Eşleme kontrolü: |rp| > 0.5 olan gün atılır;
  ilk 30 geçerli gündeki medyan |rp| > 0.2 olan coin tamamen atılır (ticker çakışması). Upbit KRW 30 gün medyan hacmi ≥ 1M $.
- **Yön (mekanizma, tek):** FADE. Prim yüksek = Kore perakendesi kovalıyor → sonra geri verir (KRW listeleme dönüşünün sürekli hali).
  En yüksek z short, en düşük z long.
- Hayatta kalma yanlılığı: Upbit API delist edilmiş marketleri vermiyor (LUNA 404). 2022'den beri 58 "거래지원 종료" duyurusu var.
  Bu coinler sinyalden düşer. **En iyi hüküm PAPER-İZLEME, sıfır ağırlık**.

## Bacak 2 — XPREM_CB (Coinbase USD)
- Aynı tanım, Coinbase USD kapanışlarıyla (rp = log(CB_i / CB_BTC) − log(m_i · B_i / B_BTC)). Coinbase delist edilmiş ürünlerin mumlarını da
  veriyor (RNDR örneği). Kapsam, indirmeden sonra yıl başına sayılır ve raporlanır. Coinbase 30 gün medyan hacmi ≥ 1M $.
- **Yön (mekanizma, tek):** FOLLOW. Coinbase primi = ABD spot talebi (kurumsal dahil) → devam eder. En yüksek z long, en düşük z short.

## Bacak 3 — DEFI (DefiLlama)
- Protokol → token: `/protocols` (sembol, `parentProtocol`). Ana protokol altında toplanır ve sembol Binance perp'iyle eşlenir. Eşleme
  listesi ham çıktıya yazılır.
- Sinyaller: FEES_G = log(son 30 gün ücret / önceki 30 gün ücret), REV_G = aynısı gelirle, TVL_G = log(TVL_t / TVL_t−30).
- **Yön:** büyüyen long, küçülen short (temel momentum).

## Izgara (her bacak 9 hücre; birincil önceden sabit)
- Prim bacakları: S ∈ {1, 3, 7} × K ∈ {3, 5, 8}. **Birincil S = 3, K = 5.**
- DEFI: sinyal ∈ {FEES_G, REV_G, TVL_G} × K ∈ {3, 5, 8}. **Birincil FEES_G, K = 5** (kapsamı en geniş).

## Kapılar (birincil hücre; hepsi → PAPER-İZLEME, sıfır ağırlık)
1. `research_eval.Ctx.evaluate_series` durumu RED değil. q = üç birincil üzerinde BH.
2. 9 hücrelik ızgarada PBO (`rc.pbo_cscv`, S = 16) ≤ 0.5 ve ızgara medyan seçim Sharpe'ı > 0.
3. 2 × maliyetle seçim Sharpe'ı > 0.
4. |korelasyon| F1 ile ≤ 0.3 ve H ile ≤ 0.3.
5. 2024-01-01 → 2026-10-14 Sharpe'ı > 0.
Betimleyici: yıllık Sharpe, long / short bacak ayrı, devir, kapsam (gün başına coin), `rc.contribution` (F1'e eşit riskle ekleme), DSR.

## Çıktı
`tools/indep_legs_data.py` (Upbit, Coinbase, DefiLlama → `data/snapshots/indep_legs_20261125`, sha256 manifest), `tools/indep_legs.py`,
`tests/test_indep_legs.py`. `RESULTS_indep_legs.md`, `raw/indep_legs.json`, `raw/grid_daily.parquet`.
Defter: `XPREM_KR_S3K5`, `XPREM_CB_S3K5`, `DEFI_FEES_K5` (posthoc değil) ve ızgara hücreleri `*_GRID`.

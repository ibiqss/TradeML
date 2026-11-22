# XSM haftalık altcoin momentum — tam Binance evreninde yeniden test (ön kayıt, 2026-11-22)

Bu plan sonuçlardan önce yazıldı ve commit edildi. Önceki çalışma `analysis/reports/binance_single_venue_20261122/` yalnız yerelde
indirilmiş 52 altcoinde koştu (seçilim riski: çoğu 2026'ya kadar hayatta kalan coinler). Bu çalışma aynı kuralı, değiştirmeden,
Binance USD-M'in o dönemde işlem görmüş bütün USDT perp'lerinde (delist edilenler dahil) sınar.

## Kilitli kural (tek birincil aday)
`XSM_7D_K4`, `tools/binance_alts_study.py` içindeki fonksiyonlar birebir (`build_xs_momentum_weights`, `simulate_xs_weights`,
`eligible_mask`, `run_xs_random_control`, `block_bootstrap_p`):
- Her Pazar 00:00 UTC: skor = 7 günlük getiri / son 30 günün günlük getiri std'si.
- Uygun coinler arasında en yüksek 4 coin LONG (+1/8), en düşük 4 coin SHORT (−1/8). Toplam brüt 1.0, net 0. En az 12 uygun coin.
- Uygunluk (o gün bilinenle): en az 30 günlük fiyat, son 30 gün medyan günlük hacim ≥ 10 milyon $.
- Maliyet: taker 5 bps / taraf (`REAL_USDT_BNB`), gerçek 8 saatlik funding. Veri ortada biterse 100 bps cezayla kapanış.
- Neden 7D_K4: önceki çalışmada en basit varyant ve son 3 ayda en az bozulan (−%2.7). Seçim o sonuçlar görülerek yapıldı;
  bu yüzden hüküm en fazla **PAPER-İZLEME** olabilir (`DATA_SEEN`).

## Evren ve veri
- Sembol listesi: `data/snapshots/universe_20261015/daily_quote_volume.parquet` sütunları (672 USDT perp; BTC, ETH, SOL yok, delist
  edilenler var). Hariç: altın tokenları `PAXGUSDT`, `XAUTUSDT` (kripto değil).
- Günlük kline (1d) ve funding: aktif semboller için Binance açık REST API (`/fapi/v1/klines`, `/fapi/v1/fundingRate`), REST'in
  vermediği (delist edilmiş) semboller için Binance Vision aylık arşivi (S3 aynası). Snapshot: `data/snapshots/binance_um_1d_20261122/`
  (+ manifest, sha256).
- Günlük kapanış = 1d kline kapanışı, ertesi gün 00:00 UTC'ye yazılır; günlük hacim aynı şekilde (önceki çalışmayla aynı zamanlama).
- Dönem: 2021-12-01 → 2026-10-14 veri; değerlendirme `research_core` dönemleri (SEL0 2022-03-01 → END 2026-10-14; half1 / half2 / test).

## Karar kapıları (önceki planla aynı)
1. Blok bootstrap (14 gün, 2000 çekiliş) `P(Sharpe ≤ 0) ≤ 0.10`.
2. half1, half2, test ayrı ayrı Sharpe ≥ 0.
3. 2× maliyette (10 bps / taraf) tüm dönem Sharpe > 0.
4. Aynı haftalarda aynı K ile rastgele coin seçimi (500 çekiliş): `p_rand ≤ 0.10`.
Tek birincil aday olduğu için BH gerekmez. Hepsi geçerse **PAPER-İZLEME**, değilse **RED**. Deftere `XSM_7D_K4_FULLU`,
bayraklar `DATA_SEEN`, `BINANCE_ONLY`, `MARKET_NEUTRAL`.

## Portföy (senin kuralın: ham getiriyle tam boy üst üste)
- G = F1 (BTC/ETH/SOL, |z24| ≥ 0.75, `fo.book`) × DVT; H = G × ücret çarpanı (`f1_fees.fee_mult`), `f1_bigday.py` ile aynı kurulum.
- Raporlanacak: G, G + XSM (brüt 1.0), G + XSM (brüt 0.5); aynısı H için. Toplam %, MaxDD %, Sharpe, half1 / half2 / test Sharpe,
  pozitif ay %, en uzun su altı. Ayrıca XSM–F1 korelasyonu.
- Eşleşmiş kazanç: `research_eval.overlay_paired_gain(G, G + XSM)` betimleyici (karar kapısı değil).

## Betimleyici (karara girmez)
- Aynı tam evrende `XSM_14D_K4`, `XSM_7_21_K4`, `XSM_7D_K3`.
- Hacim eşiği 50 milyon $ (`XSM_7D_K4_50M`): veri görüldükten sonra öne sürülen varyant; yalnız karşılaştırma için.
- 52 coinlik eski evrenle aynı kuralın yan yana sonucu; tam evrende günlük uygun coin sayısı.
- Delist cezası 100 → 300 bps duyarlılığı.
- Küçük hesap uygulanabilirliği: 8 coin × en az 5 $ emir → gereken en küçük sermaye.

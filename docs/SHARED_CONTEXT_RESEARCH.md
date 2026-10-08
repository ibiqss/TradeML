# Az aile, ortak bağlam — araştırma sözleşmesi

Tarihsel aile teşhisi. 2026-10-05 itibarıyla yeni candidate-independent
context join'i `research/features/market_context.py` ve
`research/execution/context_inputs.py` ile ortak hatta bağlanmıştır;
güncel sözleşme [MARKET_CONTEXT_V7](MARKET_CONTEXT_V7.md).
Bu dosyanın aşağıdaki eski aday haritası/onayları yeni programa taşınmaz.

Bu belge yeni alpha veya eski beş adayın onayı değildir. RESEARCH_PROTOCOL.md
üst süreçtir. Mevcut kimlikler, rejimler, parametreler ve ledger'lar değişmez.

## Koddan doğrulanan aile haritası

| Korunan aday | Uygulama ailesi | Mevcut fark; birleştirilmez |
|---|---|---|
| LONG_FROZEN_CORE_69K | Structure/expansion LONG | Kaynakta coin bazlı kurallar; gecikme 4, H48/koşullu H96, kapanmış kayıplarla pause |
| LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER | Barrier-path LONG | SIDEWAYS_LOWVOL, q70, 6 bar teyit gecikmesi, H48 |
| LONG_TRANSITION_BARRIER_PATH_CLASSIFIER | Barrier-path LONG | TRANSITION, q70, 0 teyit gecikmesi, H48 |
| SHORT_70K_SIDEWAYS_FEATURE_GUARD | Return-ranker SHORT | SIDEWAYS_LOWVOL, q80, peer/range/ATR guard, BTC/ETH/SOL 2/5/4 gecikme, H72 |
| SHORT_70K_TARGETED_CAUSAL_RANKER | Return-ranker SHORT | TRANSITION, q70, BTC/ETH/SOL 2/4/4 gecikme, H96 |

Kaynak: [dondurulmuş adapter](../tools/rerun_five_registered.py) ve
[core blueprint](../analysis/strategy_factory/blueprints/long_69k_parent_core_v1.json).
Üç kod ailesi, üç bağımsız ekonomik edge kanıtı demek değildir. Regime filtresini
kaldırmak mevcut stratejiyi değiştirir; bu çalışmada yapılmaz.

## Ortak katman

`analysis/strategy_factory/shared_context.py` araştırma yardımcı modülüdür;
runtime veya mevcut araştırma adapter'larına henüz bağlanmamıştır.

- Aynı OHLCV tanımlarından trailing fiyat verimliliği, ATR-normalize fiyat
  konumu, range expansion ve 24 bar getiri.
- BTC/ETH/SOL aynı timestamp: ortak sepet, relative strength, breadth.
  Bir coin eksikse üç coinlik sepet hesaplanmış sayılmaz.
- Her context girdisinde observation-end, gerçek available-at ve kaynak hash'i.
  Saatlik mum kapanışı, OI/funding/flow'un yayın saatinin kanıtı değildir.
- Gereken kaynak ve freshness sınırı deney planında açıkça tanımlanır.
  Gelecek, eksik, stale veri NON_COMPARABLE. Nötr değerle doldurma yok.
- CONTEXT_AVAILABLE, ALLOW veya kalite PASS değildir. Henüz ekonomik policy yok.

Bu sürümün sepeti üç getiri ortalamasıdır; legacy feature katmanındaki medyanla
aynı sayılmaz. Yeni tanımlar eski modeli sessizce beslemez. Fiyat özellikleri
OI/flow'un bağımsız bilgi sunduğunu da kanıtlamaz.

## İlk ekonomik deney — sınırları

Önce LONG_FROZEN_CORE_69K referansında tek ortak context hipotezi. Beş adayı
aynı anda tarayıp en iyi görüneni seçme yok; coin/rejim/eşik çapraz grid'i yok.
Mevcut kaynak availability denetimi tamamlanmadan ekonomik koşu başlatılmaz.

1. Baseline sinyal, lifecycle, gecikme, H48/H96 ve maliyet hash'lerini kilitle.
2. Signal anına point-in-time context bağla; train/eval penceresini ve mevcut
   holdout'un önceden görüldüğünü açıkça kaydet. 730 gün veri kapsamı korunur.
3. Tek hipotez ve en fazla baseline + bir allow/skip policy için önkayıt.
   Eşik ancak train'de; outcome'u henüz bilinmeyen trade train'e girmez.
4. Aynı ledger'da attribution ayrı, executable replay ayrı: skip edilen trade
   pause ve sonraki pozisyonları değiştirebilir. Ledger'dan satır silmek replay
   yerine kullanılamaz.
5. Winner kaybı, loser tasarrufu, yeni/kaçırılan işlemler, net katkı; coin ve
   rejim kırılımı teşhis içindir, yeni ayrı eşikler seçmek için değil.
6. Purged refit WF ve maliyet sonrası kanıt yetersizse RESEARCH_MORE/REJECT.
   Baştan kâr hedefi tutturma, eski holdout'u yeni lockbox sayma yok.

İkinci aileye ancak bu ilk karşılaştırma raporlandıktan sonra geçilir. Ortak
katman işe yaramazsa yeni dallar açmak yerine hipotez reddedilir. Çıkış/risk
optimizasyonu bu entry/context deneyine karıştırılmaz.

## İlk deney sonucu — 2026-09-06

Önkayıt: `core_context_counterflow_20260906_v1`. Baseline ve tek ortak 6 saatlik
counterflow veto denendi; tuning veya coin/rejim başına eşik yok. Bir saat ek
OHLCV yayın gecikmesi varsayıldı; arşivde gerçek yayın zamanı kanıtlanamadı.
Bu nedenle koşu yalnız **koşullu tarihsel tanı**, bilimsel kabul değil.

- Baseline: 730 günlük tarihsel tanı +69.255,75 bps; evaluation 85 trade,
  +17.420,19 bps. Önceki evaluation ledger'ı birebir eşleşti.
- Filtre: tarihsel tanı +48.617,48 bps; evaluation 77 trade, +12.386,70 bps.
- Evaluation katkısı −5.033,48 bps; son 120 gün katkısı −937,29 bps.
- Üç coinde de evaluation neti azaldı. Fixed hypothesis **REJECT**;
  baseline, katalog ve runtime değiştirilmedi.
- Rapor ve her iki ledger'ın fiyat/maliyet/pencere mutabakatı geçti.
  Publication, tam streaming lifecycle, WF, MC, bağımsız sinyal ve portföy
  kanıtı eksik olmaya devam ediyor; bunlar PASS değil.
- Ortak context + governance/backtest regresyon paketi: **60 test geçti**.
  Önkayıttan önce gap sonrası satır kaydırma hatası bir testte yakalanıp giderildi.

[Değişmez deney raporu](../analysis/reports/shared_context/core_context_counterflow_20260906_v1/report.md)
ve [kapı denetimi](../analysis/reports/shared_context/core_context_counterflow_20260906_v1/gate_audit.json).

Sonuç ortak context mimarisini reddetmez; bu core için negatif kısa momentumun
tek başına veto olarak kullanılmasını desteklemez. Yeni hipotez, kaynağın
gerçek yayın zamanları ve mekanizmaya ek bilgi getirdiğine ilişkin gerekçe
olmadan başka eşiklere/coin dallarına geçilmez.

## Temel katmanın sınırı

Aile haritası ve point-in-time veri sözleşmesi runtime'a bağlanmamıştır.
Sentetik unit testleri ham tarihsel verinin yayın zamanlarını doğrulamış
sayılmaz. İlk karşılaştırma yukarıda raporlandı; shadow bundle veya live işlem
üretilmedi. Kaynak availability adapter'ı için doğrulanabilir yayın kanıtı hâlâ
gereklidir; dosya mtime'ı bu kanıtın yerine geçmez.

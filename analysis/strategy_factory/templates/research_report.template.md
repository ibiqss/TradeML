# Araştırma sonuç raporu — <experiment_id>

## Kimlik ve karar

Aday/version; kayıt yolu/hash; rapor JSON yolu/hash; araştırma durumu; live BLOCKED.

## Soru ve kapsam

Hipotez, yanlışlama ölçütü, baseline, değişen tek katman, değişmeden kalan katmanlar. Coin/rejim/timeframe/tarih aralığı. Holdout daha önce görüldü mü?

## Veri ve üretim

Kaynaklar ve hash'ler, context availability/coverage, eksikler, kod ve bağımlılık sürümleri, seed. Signal → entry → outcome saat semantiği. Eğitim/purge/embargo ve gerçek fit/inference aralıkları.

## Bütün denemeler

| Trial | Parametre hash | Durum | Train seçim ölçütü | Kanıt | Red/iptal nedeni |
|---|---|---|---|---|---|

Yalnız kazananları değil bütün denemeleri ekle. Seçim holdout'tan bağımsız mı?

## Ekonomik sonuç — birim ve senaryo açık

| Dönem | İşlem | Net bps | Kazanç | Kayıp | PF | DD/bazı | Maliyet | Baseline farkı |
|---|---|---|---|---|---|---|---|---|
| Train diagnostic — başarı sayılmaz | | | | | | | | |
| Evaluation | | | | | | | | |
| Holdout — seen/untouched belirt | | | | | | | | |
| Recent 120d | | | | | | | | |

Coin/rejim katkısı; overlap; aynı-fill ve executable stress ayrımı. Bps toplamını bileşik cüzdan getirisi olarak sunma.

## Trade katkısı ve yoğunlaşma

Kazananlardan kazanılan/kaybedilen; loser'lardan kurtarılan/eklenen zarar; atlanan winner maliyeti ve loser faydası. Top-1/top-3 katkı, dönem/coin yoğunlaşması. Örnekleri sonradan bilinen final label ile canlı tetikleyiciye dönüştürme.

## Sabit kontrol matrisi

Causality; data coverage; ledger arithmetic; purged rolling refit; Monte Carlo; shifted/random/latency; cost stress; ayrı sinyal implementasyonu; synchronous portfolio MTM. Her biri PASS / FAIL / NOT_VALIDATED / NON_COMPARABLE ve evidence yolu/hash'i ile.

## Sınırlamalar ve sonuç

Hangi iddialar bu kanıtla yapılamaz? Hipotez reddedildi mi? Bir sonraki tek önkayıtlı adım nedir? Yeni shadow/live işlemi yapılmadığını belirt.

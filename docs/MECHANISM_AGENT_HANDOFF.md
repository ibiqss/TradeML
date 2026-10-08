# Tarihsel mechanism-v1 devir sözleşmesi

Durum (2026-10-04): aşağıdaki kapsam/dil/bütçe eski v1 kampanyasının tarihsel
sözleşmesidir, yeni bir görev veya yeni arama izni değildir. Eski üçlü emekliye
ayrılmıştır. Yeni ortak veya coin-özel hipotezler tam blueprint ve v2 kayıtla
`RESEARCH_PROTOCOL.md` / `RULE_PIPELINE_RUNBOOK.md` akışını kullanır; eski
730 gün, iki LONG boşluğu veya `MECH_LONG_` isim öneki yeni kapsamı belirlemez.

Tarihsel v1 görevi yalnız SIDEWAYS_LOWVOL LONG ve TRANSITION LONG,
BTC/ETH/SOL, 730 gündü; Core ve SHORT değiştirilemiyor, HIGH_VOL_TREND kapsam
dışında kalıyordu. Bu tarihsel kimlik/sonuçlar korunur; eski beşli acceptance
tekrar edilmiş sayılmaz. Yeni proposal agent'ları yine JSON-only çalışır;
bakımcı desteklenen programı v2'ye bağlar, agent ad-hoc motor açmaz.

Bu devir sözleşmesi legacy `mechanism_pipeline_v1` lane'ini anlatır. Güncel v1
runner yeni öneriyi authoritative koşu olarak çalıştırmaz: `run` yeni öneride
`CAPABILITY_REQUIRED` ile, kampanya bütçesi claim edilmeden önce fail-fast durur.
Yeni kampanya mührü bu capability engelini çözmez. Bu lane yeni alpha araması
veya v2 migration değildir; yeni yürütme yeteneği bakımcı değişikliği gerektirir.

## Agent'ın yapabileceği iş

1. Piyasa mekanizmasını, beklenen fiyat/context sırasını ve yanlışlanabilirliğini açıkla.
2. `analysis/strategy_factory/mechanism_pipeline/proposal.example.json` biçiminde
   `analysis/strategy_factory/ideas/mechanism_proposals/<id>.json` oluştur.
3. Hazır hattın `catalog`, `check`, `status`, `verify` komutlarını kullan.
   Yeni öneride `run` fail-fast durur; yeni rapor üretilmez.
4. Varsa tarihsel JSON ve Markdown raporlarını yorumla. Sonucu veya kapıları elle düzeltme.

**Python, backtest, veri/feature kodu, maliyet, kapı, kampanya, test ve rapor yazmak
veya değiştirmek yasak.** Yeni özellik gerekiyorsa `CAPABILITY_REQUIRED` olarak
bakımcıya bildir. Rastgele script açarak desteklenmeyen bir mekanizmayı uygulama.
Bu bir çalışma sözleşmesi ve hash denetimidir; aynı yetkili işletim sistemi
kullanıcısına karşı bir güvenlik sandbox'ı değildir.

```powershell
python -m analysis.strategy_factory.mechanism_pipeline catalog
python -m analysis.strategy_factory.mechanism_pipeline check --campaign <MAINTAINER_SEALED_CAMPAIGN_ID> analysis/strategy_factory/ideas/mechanism_proposals/my_mechanism.json
python -m analysis.strategy_factory.mechanism_pipeline status --campaign long_gaps_730d_v10
python -m analysis.strategy_factory.mechanism_pipeline verify <research_report.json>
```

`check` yalnız proposal sözleşmesini denetler; koşu veya acceptance değildir.
Yeni öneri için `run` komutu bilinçli olarak fail-fast `CAPABILITY_REQUIRED`
döndürür ve kampanya trial bütçesini tüketmez. `status` ve `verify`, mevcut
tarihsel kayıtları incelemek içindir.

`<MAINTAINER_SEALED_CAMPAIGN_ID>` is deliberately a placeholder. Historical
campaign identity and seal are immutable; an agent must not substitute an old
id or invent a new one. A maintainer-published seal may be needed for campaign
inspection or proposal checks, but by itself it does not enable v1 `run` for a
new authoritative trial.

Tarihsel sealed campaign politikası en fazla **12 mekanizma/horizon denemesi**
içerir; hata ve kesintiler claim edilmişse bütçeden düşer. Aynı mekanizmayı ad
değiştirerek tekrar çalıştırmak engellenir; yeni eşik/horizon yeni denemedir.
Bu kayıtlar yeni koşu izni değildir: güncel v1 `run` capability kontrolünde,
kampanya claim'inden önce durur. Süreç aniden ölerek RUNNING bırakmış tarihsel
kayıt bakımcı tarafından incelenmeden tekrar koşulmaz. `maintainer-seal`
araştırma agent'ının komutu değildir.

## Bildirim dili

Her öneride dört zorunlu koşul vardır: setup, trigger, confirmation, invalidation.
Sinyal = doğru rejim AND setup AND trigger AND confirmation AND NOT invalidation.
Hepsi kapanmış saatlik mum üzerinde değerlendirilir. Giriş sonraki mum açılışı,
çıkış girişten H mumun son kapanışıdır; H=24/48/72/96/120/144.
Bu aşama ham mekanizmadır: MAX_TIME yerine gizlice stop, trailing veya kaldıraç ekleme.

- Karşılaştırma: `left`, `op`, `right`; op: gt/ge/lt/le/cross_above/cross_below.
- Operand: sayı veya `{"feature":"return_3","lag":0}`; lag 0–168, negatif yasak.
- Sağ operand train-only quantile olabilir:
  `{"feature":"return_3","lag":0,"quantile":0.7}`. Her coin/rejim için yalnız
  geçmiş eğitimden fit edilir; WF'de yeniden kalibre edilir.
- Mantık: `{"all":[...]}` veya `{"any":[...]}`.
- Geçmiş olay: `{"within":12,"rule":{...}}`; son 12 kapanmış mumda koşul.
- Eksik/stale gerekli veri, tersine çevrilmiş invalidation üzerinden izin üretemez.
- Yeni feature, formül string'i, import/eval ve keyfi executable desteklenmez.

## Feature birimleri ve sınırlar

Getiriler `return_1/3/6/12/24/48`, `ema_gap_24`, `ema_slope_12`, `vwap_gap_24`,
`oi_change_6/24`, `peer_return_24`, `relative_return_24`, `atr_pct` ve
`funding_rate` **ondalık orandır**: 0.01=%1=100 bps.

`range_position_48`, `close_location`, wick payları, `atr_rank_240`,
`efficiency_96`, `breadth_24` oran/percentile'dır. `volume_ratio_24`,
`shock_ratio`, `compression_24_96` boyutsuz çarpandır. `flow_delta` büyük
işlem (10k quote) net delta / toplam quote hacmi; `flow_mean_6` bunun 6-bar
ortalamasıdır. Tick CVD veya tüm taker akışıyla aynı değildir.

`vwap_gap_24` kapanış fiyatı × hacim proxy'sidir, gerçek trade VWAP/AVWAP değildir.
Peer diğer iki coin; breadth yalnız BTC/ETH/SOL'dur, tüm piyasa genişliği değildir.
OI en fazla 10 dakika eski gözlemle backward join edilir; funding en fazla8 saat.
Kaynak yayın gecikmesi bilinmediğinden tarihsel timestamp, gerçek API gecikmesini
kanıtlamaz. Ham kaynaklar değişirse kampanya hash kontrolü durdurur.

## Tarihsel v1 koşularındaki otomatik kanıt

Aşağıdaki yöntem listesi v1 kampanyalarında üretilmiş tarihsel artefaktları
tanımlar. Yeni proposal'lar v1 `run` aşamasına ulaşmadığından bu liste yeni bir
v2 koşusunun veya migration'ın tamamlandığı anlamına gelmez.

Kayıt, source/code snapshot, fit kaydı, altı geçmişten yeniden kalibrasyon/replay
fold'u, kanonik ledger, **Backtrader bar-driven execution**, prefix causality,
shift/random/latency, signed funding ve maliyet hassasiyeti, 10.000 haftalık
blok bootstrap, Core overlap, rapor arithmetic ve receipt doğrulaması otomatik.

730 günün ilk %70'i eğitim tanısı; son %30'u değerlendirmedir. Son bölüm daha
önce görüldü: **untouched holdout değildir**. 80 işlem eşiği değerlendirmeye
uygulanır; eğitim işlemleri bu eşiği veya headline kârı şişiremez. Her denemenin
sonucuna bakıldıkça seçim yanlılığı artar; bütçe bunu sınırlasa da ortadan kaldırmaz.

S0=0 yalnız tanı; S1/S2/S3/S4=20/50/100/200bps round-trip + tarihsel funding.
Bunlar ham maliyet hassasiyetleridir; hesap komisyonu, orderbook capacity veya
önceki ekonomik replay'in yerine geçmez. Latency ayrı kontrol olarak raporlanır.
MC eşzamanlı ham MTM bps yoludur, kaldıraçlı wallet bootstrap **değildir**.
Funding toplamı bu MC tanısında çıkışta yazılır; tam cash-timed risk yolu değildir.

`RAW_RESEARCH_SURVIVOR` yalnız bu sınırlı ham araştırma kontrollerini ifade eder.
Ortak raporda portfolio_risk, wallet Monte Carlo ve ayrı implementasyonla sinyal
doğrulaması NOT_VALIDATED kalır. Backtrader'ın bağımsız fill/lifecycle doğrulaması
gerçektir; aynı feature formülleri başka implementasyon kanıtı değildir.
Koruyucu stop/risk profili, beşli portföy, ekonomik kapasite ve yeni ileri dönem
kanıtı tamamlanmadan shadow/live ready ilan etme.

## Bakımcı işleri

Kod/feature veya execution contract genişlemesi yalnız bakımcı değişikliği ve
regresyon testinden sonra yeni version/seal ile yapılır. Eski kampanya/code.zip,
deneme kayıtları ve sonuçlar korunur. Bakımcı yeni onay olmadan strateji aramaz.
Tarihsel v1 `MECH_LONG_` paketleme yolu merkezi COMPLETE receipt ister;
güncel v2 paketleme ise governed rapor ve bütün zorunlu kapıları doğrular,
isim öneki v1'e dispatch etmez. JSON'u elle yazmak veya eski lab'dan aynı ismi
vermek hiçbir hatta kabul kanıtı değildir.

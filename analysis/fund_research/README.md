# Fund Research Lab — Phase 1

This is a research-only namespace for Turkish mutual funds. It does not touch
the Binance live bot or create an approved strategy.

## Source hierarchy

1. **TEFAS** — point-in-time daily NAV, fund membership and portfolio
   breakdown. `tefas_snapshot.py` caches the raw JSON response before producing
   `fund_snapshot_v1.parquet`.
2. **KAP** — fund information form/prospectus, official fund type, benchmark,
   risk, management/total expenses, redemption rules and document history.
3. **Ziraat** — a secondary execution layer: whether a shortlisted fund is
   actually purchasable from the user's channel, cutoff time, execution valör,
   minimums and channel-specific costs. It does not drive the primary
   performance or exposure analysis.

TEFAS visibility is not proof of Ziraat eligibility. BES (`EMK`) and
qualified/alternative products (`GYF`, `GSYF`, and serbest funds found in KAP)
remain separate universes and must not be mixed into the retail ranking.

## First artifact

```powershell
python -m analysis.fund_research.tefas_snapshot `
  --as-of 2026-08-07 `
  --kinds YAT BYF EMK GYF GSYF `
  --include-breakdown `
  --output-dir data/fund_research
```

The command writes immutable raw responses, a canonical Parquet snapshot, a
SHA-256 manifest, and a coverage report. `--dry-run` writes only the request
plan, which is useful when checking the endpoint without network access.

The first pass is **audit-only**. `promotion_allowed` is always `false` until
KAP/Ziraat enrichment, tax/fee modeling, survivorship handling, and
out-of-sample category benchmarks are complete.

Apply the first non-ranking investability screen with:

```powershell
python -m analysis.fund_research.investability_screen
```

It keeps the whole snapshot but separates public retail candidates from
name-flagged serbest/özel/nitelikli candidates and BES/real-estate/venture
universes. Every label is marked `UNVERIFIED_ZIRAAT` until the channel-specific
eligibility table is joined.

Backfill daily NAV for category-level risk/performance work with the resumable
history command. The API is rate-limited; the default thirteen-second pause is
intentional and cache hits do not sleep:

```powershell
python -m analysis.fund_research.tefas_history `
  --start 2025-08-07 --end 2026-08-07 `
  --kinds YAT BYF --output-dir data/fund_research/history
```

Preliminary category metrics can then be generated. The queue is explicitly
gross-NAV and audit-only; it is not an investment recommendation:

```powershell
python -m analysis.fund_research.fund_metrics `
  --history data/fund_research/history_1y/tefas_nav_history_v1.parquet `
  --screen data/fund_research/investability_screen_v1.parquet
```

Enrich the research queue with official KAP metadata, the point-in-time
Ziraat branch dealing table, and a dated tax scenario registry:

```powershell
python -m analysis.fund_research.kap_metadata
python -m analysis.fund_research.ziraat_channel
python -m analysis.fund_research.tax_rules
python -m analysis.fund_research.funnel_report
```

The funnel records branch-table listing, buy/sell cutoff and valör terms, and
tax scenarios separately. A fund missing from the branch table is labelled
`BRANCH_TABLE_NOT_LISTED`, not declared impossible to buy through mobile or
internet channels. Tax is scenario-only: acquisition date, investor status,
and legally verified fund class are still required before any net-return
comparison.

KAP sayfasındaki stabil `itemKey` alanlarıyla güncel şemsiye fon tipini
denetlemek için:

```powershell
python -m analysis.fund_research.kap_category_audit
```

Bu audit, mevcut isim-sezgisi kategorisiyle crosswalk üretir. KAP’ın bugünkü
tipi geçmiş NAV dönemlerine geriye dönük uygulanmaz; tarihsel kategori geçerlilik
tarihleri ve birleşme/halef zinciri çözülmeden kategori bazlı OOS sonuçları
kesin kabul edilmez.

KAP sayfasındaki “Geçmiş kayıtları gör” düğmesinin gerçekten tarihsel kayıt
gömüp gömmediğini ayrıca denetlemek için:

```powershell
python -m analysis.fund_research.kap_lifecycle_audit `
  --raw-dir data/fund_research/kap_retail_5y/raw_pages `
  --funnel data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet `
  --output-dir data/fund_research/kap_lifecycle_audit_5y
```

Mevcut sunucu yanıtı düğme etiketini taşısa da ikinci lifecycle kaydını
gömmezse durum `CURRENT_PAGE_ONLY_HISTORY_NOT_EMBEDDED` olarak tutulur; bu
durumda güncel şemsiye tipi eski NAV tarihlerine uygulanmaz.

KAP'ın ayrı **Tasfiye Olmuş Fonlar** dizini de survivorship denetiminin kapsam
kanıtı olarak tutulur. 2026-08-09 snapshot'ında YF dizini 755 satır bildirdi.
Bu satırlar henüz fon kimliği, tasfiye tarihi ve NAV geçmişiyle kayıpsız
birleştirilmediği için yalnızca `REVIEW_REQUIRED_UNTIL_LIQUIDATED_JOIN` kapısını
besler; aktif fonları veya tarihsel getiriyi otomatik olarak yeniden etiketlemez.

TEFAS kodu ile KAP kodunun ayrıştığı BYF kayıtları için, ham sayfayı
değiştirmeden yalnızca URL/kimlik crosswalk'i üretmek için:

```powershell
python -m analysis.fund_research.kap_url_crosswalk `
  --queue data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet `
  --directory data/fund_research/kap_retail_5y/kap_fund_directory.html `
  --output-dir data/fund_research/kap_url_crosswalk_5y
```

`EXACT_NAME` kimlik eşleşmesidir; `FUZZY_NAME_REVIEW` ve `UNRESOLVED` kayıtlar
manuel/yeniden indirme kanıtı olmadan metadata'ya geçirilmez.

KAP’taki fon bazlı dağıtım yerlerini Ziraat şube tablosundan ayrı denetlemek
için:

```powershell
python -m analysis.fund_research.ziraat_kap_channel_audit `
  --funnel data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet `
  --output-dir data/fund_research/ziraat_kap_channel_audit_5y
```

Bu audit, açık “Ziraat” ifadesini generic “TEFAS” ifadesinden ayırır; generic
TEFAS rotası Ziraat mobil/internet erişiminin kanıtı olarak kullanılmaz.

Ziraat’ın daha geniş kamu fiyat yüzeyini de hash’li snapshot olarak almak için:

```powershell
python -m analysis.fund_research.ziraat_prices_snapshot `
  --output-dir data/fund_research/ziraat_prices `
  --as-of 2026-08-09
```

Fiyat sayfasında listelenmek, emir girişinin veya yatırımcı uygunluğunun
kanıtı olarak kullanılmaz; yalnızca ayrı bir public-surface sinyalidir.

Bu kanıtı net baseline ile mutually-exclusive bucket'lar halinde karşılaştırmak
için:

```powershell
python -m analysis.fund_research.execution_subset_analysis
```

Çıktı 752 fonu daraltmaz; public fiyat/şube/KAP kanıtının sonuçlarla ilişkisini
diagnostic olarak gösterir ve emir/gerçekleşme garantisi vermez.

20 çeyreklik as-of panelinde fon bazlı tekrar görünürlük/pozitiflik teşhisi için:

```powershell
python -m analysis.fund_research.quarterly_consistency
```

Altı hücre ve %60 pozitiflik eşikleri yalnızca sabit surveillance bayrağıdır;
benchmark veya kanal doğrulaması olmadan fon seçimi yapmaz.

The one-year and five-year queues are compared with:

```powershell
python -m analysis.fund_research.horizon_stability
```

The resulting overlap is a stability diagnostic only. A fund appearing in both
horizons has not passed a benchmark, after-cost, tax, lifecycle, or suitability
gate.

The full analysis spine is built from all history rows and the provisional
retail subset—not from the 47-fund smoke queue:

```powershell
python -m analysis.fund_research.master_panel
```

This writes `fund_master_panel_v1.parquet` (all historical funds) and
`fund_retail_panel_v1.parquet` (all provisional retail candidates). Missing KAP
or channel evidence is retained as an explicit unknown status.

The first full-universe, forward-looking baseline is:

```powershell
python -m analysis.fund_research.rolling_baseline
```

It emits point-in-time 1-month/3-month/1-year cells for all 752 provisional
retail candidates, gross NAV and two tax scenarios separately. Fees, valör and
benchmarks remain explicit pending fields; unavailable forward cells are not
silently dropped.

Descriptive category aggregates (still heuristic and nominal) are generated
with:

```powershell
python -m analysis.fund_research.category_baseline
```

These summaries are not rankings: Turkish inflation, fund fees, valör, FX and
category benchmarks are still pending.

The first net-execution baseline is generated with:

```powershell
python -m analysis.fund_research.net_baseline
```

It applies the dated tax scenarios, applies entry/exit commissions only when
both fields are explicit, and keeps management-fee disclosures as metadata
instead of subtracting them twice from the NAV path. It also emits one-day and
three-day valör stress cells plus a conservative Ziraat branch-table scenario
for listed codes. Unknown channel terms remain unknown.

Net baseline üstündeki kategori, dönem ve fund-horizon tutarlılık teşhisi:

```powershell
python -m analysis.fund_research.deep_analysis
```

Çıktıdaki `surveillance` satırları yalnızca sonraki veri geçişini yönlendirir;
fon önerisi veya terfi anlamına gelmez.

Üç sabit tarihli baseline'ın rejim duyarlılığını azaltmak için aynı hesabı
takvim ayı sonlarında yeniden çalıştıran aylık schedule:

```powershell
python -m analysis.fund_research.rolling_monthly
python -m analysis.fund_research.net_baseline `
  --rolling data/fund_research/rolling_monthly_5y/fund_rolling_baseline_v1.parquet `
  --output-dir data/fund_research/net_baseline_monthly_5y
python -m analysis.fund_research.deep_analysis `
  --net data/fund_research/net_baseline_monthly_5y/fund_net_baseline_v1.parquet `
  --output-dir data/fund_research/deep_analysis_monthly_5y
```

Bu schedule 60 as-of tarihi ürettiğinde `REGIME_STABILITY` yalnızca `REVIEW`
olur; benchmark-relative, vergi/valör ve kanal doğrulaması tamamlanmadan
promotion kapısı açılmaz.

Fonların hangi araçlara maruz kaldığını ve farklı elde tutma sürelerini birlikte
inceleyen ana analiz katmanı:

```powershell
python -m analysis.fund_research.horizon_exposure_analysis
```

Bu komut 752 aday için 1/2/3/4/5/6/9/12 aylık takvim pencerelerini, ileri NAV
getirisini, pozitiflik oranını, peer-excess'i, MFE/MAE ve yol drawdown'ını
üretir. Aynı çıktıda TEFAS'ın son portföy dağılımı; yerli/yabancı hisse,
borçlanma, para piyasası, katılım/kira sertifikası, kıymetli maden, fon/ETF,
gayrimenkul-girişim ve türev/diğer gruplarına ayrılır. Portföy dağılımı tek
snapshot olduğu için geçmiş aylara geriye dönük uygulanmaz.

TEFAS ekranındaki `1 Ay` değeri tamamlanmış takvim ayı değil, son mevcut NAV'a
giden kayan penceredir. Bu nedenle komut ayrıca `fund_horizon_trailing_v1.parquet`
ve `fund_horizon_trailing_summary_v1.parquet` altında güncel 1/3/6/9/12 aylık
trailing sonuçları üretir. Yeni fonlar yalnızca kısmi geçmişe sahipse açıkça
`TRAILING_NOT_AVAILABLE` kalır; tamamlanmamış ay sessizce tam aylık veri gibi
etiketlenmez.

BYF'lerde TEFAS karşılaştırma ekranıyla aynı baz kullanılır: varsa
`exchange_bulletin_price`, yoksa açıkça NAV fallback'i. Normal yatırım fonları
NAV serisiyle ölçülür; böylece ZTR/ZTK gibi borsa yatırım fonlarında ekrandaki
getiri ile araştırma serisi birbirine karıştırılmaz.

Uzun süre yükselen fonları tek bir kümülatif getiriyle seçmemek için trend
sürekliliği katmanı:

```powershell
python -m analysis.fund_research.trend_persistence
```

Bu katman aylık pozitiflik oranı, 3/6/12 aylık rolling pozitiflik, pozitif ay
serisi, log-NAV eğimi ve R², yıllıklaştırılmış getiri/oynaklık, Sortino,
drawdown ve güncel trailing getiriyi birlikte üretir. Fonlar `PERSISTENT_MATURE`,
`PERSISTENT_SHORT_HISTORY`, `RECENT_UPTREND_UNPROVEN` ve
`INCONSISTENT_OR_UNPROVEN` olarak işaretlenir. Bu bir tahmin veya terfi skoru
değildir; para piyasası gibi düşük oynaklıklı carry fonlarının sırf kesintisiz
pozitif oldukları için hisse fonlarından otomatik olarak “daha iyi” seçilmesini
önlemek için kategori ve mekanizma ayrıca okunmalıdır.

Trend kuralının geleceği tahmin edip etmediğini görmek için sabit walk-forward
testi:

```powershell
python -m analysis.fund_research.walk_forward_trend
```

Her tamamlanmış ay sonunda en az 24 aylık geçmişi olan fonlar kategori içinde
trend sürekliliğine göre sıralanır, her kategorinin ilk üçü seçilir ve sonraki
1/3/6 ay getirileri kategori medyanına karşı ölçülür. Bu, sonradan kazananı
seçme hatasını azaltır; sonuç pozitif olsa bile benchmark, vergi, valör ve
işlem maliyeti kapıları tamamlanmadan öneri değildir.

KAP'taki karşılaştırma ölçütlerinin kapsamını ve ağırlık tutarlılığını ayrıca
denetlemek için:

```powershell
python -m analysis.fund_research.benchmark_audit
```

Bu aşama yalnızca metadata auditidir; benchmark'ın tarihsel fiyat/getiri serisi
olmadan benchmark-relative alpha hesabı yapılmaz.

Rapor, Borsa İstanbul'un resmi BIST-KYD/DataStore yönlendirmesini ve tarihsel
veri/yeniden kullanım şartı durumunu `official_sources` altında ayrı bir erişim
auditi olarak taşır. Haziran 2019 tarihli resmi dosya paylaşım kılavuzunda
BIST-KYD günsonu dosyalarının sözleşmeli veri dağıtıcıları üzerinden paylaşıldığı
belirtilir; güncel ücretsiz kullanım şartı ayrıca doğrulanmadan seri indirilmez.
DataStore serisi doğrulanıp NAV paneline bağlanana kadar peer-median çıktısı dış
benchmark yerine geçmez.

Trailing-performans seçiminin sonraki dönemde işe yarayıp yaramadığını dış
benchmark olmadan, kategori-peer proxy olarak ölçmek için:

```powershell
python -m analysis.fund_research.proxy_oos
```

Bu katman leakage kontrolü yapar; yine de yalnızca araştırma teşhisidir ve
promotion kapısını açmaz.

As-of tarih seçimine duyarlılığı azaltmak için çeyreklik panel:

```powershell
python -m analysis.fund_research.rolling_quarterly
python -m analysis.fund_research.net_baseline `
  --rolling data/fund_research/rolling_quarterly_5y/fund_rolling_baseline_v1.parquet `
  --output-dir data/fund_research/net_baseline_quarterly_5y
```

Çeyreklik sonuçlar yıllık panelin yerine geçmez; robustness karşılaştırmasıdır.

Son pencere risk/çeşitlendirme teşhisi için:

```powershell
python -m analysis.fund_research.portfolio_diagnostics
```

Bu çıktı son 252 gözlenen NAV tarihinde volatilite, downside, max düşüş ve
fonlar arası NAV korelasyonu üretir. Eksik NAV doldurulmaz; stale-NAV uyarıları
ayrıca yazılır. KAP look-through holdings veya resmi benchmark serisi olmadığı
için sonuçlar yalnızca surveillance katmanıdır ve portföy tahsisi önermez.

KAP page collection can be audited without network access:

```powershell
python -m analysis.fund_research.kap_cache_audit
```

Cache coverage and parse/access unknowns are reported separately; a rate-limit
or missing page never silently removes a fund from the retail panel.

## Full report

All current artifacts are joined into one auditable JSON and Turkish Markdown
report. It is deliberately research-only and keeps the promotion gate closed:

```powershell
python -m analysis.fund_research.full_report
```

Outputs are written under `data/fund_research/full_report/`. The JSON includes
the source artifact paths and SHA-256 values, universe counts, KAP/Ziraat/tax
coverage, rolling/category baselines, explicit gates, missing evidence and
next steps. The Markdown is the human-readable handoff; neither output is a
buy/sell recommendation.

## Category note

The initial name-based category is explicitly labeled
`category_heuristic_v1`. It is a discovery aid, not an official category. The
canonical report must later carry `category_as_of_date` and document-effective
dates so a historical fund is not retroactively relabeled with today's name or
category.

# Geleceği görme denetimi — kalan adımlar (2026-10-30)

`lookahead-detector` skill'inin 1, 3, 4 ve 5. adımları (2. adım: [kaydırma testi](../shift_20261030/RESULTS_shift.md)). Kapsam CROWD-F1 / CROWD_MA200
(araştırma `crowd_context_all` + `crowd_economics`, paper `crowd_paper*.py`, kuru yürütücü `crowd_live.py`) ve K2C4 (`k2c4_features`, `k2c4_core`,
`k2c4_paper.py`). Araç `tools/lookahead_recon.py`, ham `lookahead_recon.json`; yeni testler `tests/test_money_path_causality.py` (3 test).

## Hüküm

| strateji | hüküm | dayanak |
|---|---|---|
| CROWD-F1 / CROWD_MA200 | **TEMİZ** | statik liste temiz; kesme testleri (araştırma + paper) geçiyor; canlı API ↔ Vision kararları 45/45 aynı; kaydırma testi düz |
| K2C4 | **TEMİZ** (giriş fiyatı notu) | statik liste temiz; kesme + büyüme testi geçiyor; kaydırma testi 1 saatte −28 bps, sonra düz |

## 1. Statik zaman listesi (12 madde)

Saat ızgarası "bilindiği an" ile damgalı: 1h mum açılış + 1 saatte, 5m L/S oranı create_time + 5 dk'da, OI kendi damgasında, funding özelliklerde
ceil(saat), PnL'de floor(saat).

| # | madde | CROWD | K2C4 |
|---|---|---|---|
| 1 | açılış / kapanış damgası | mumlar +1h kaydırılıyor (araştırma `read(shift=HOUR)`, paper `kline.get(t - H)`) | aynı (`k2c4_features._shifted`) |
| 2 | dolum fiyatı ↔ karar anı | 00:00 kararı 00:00'da biten barın kapanışından (karar anında bilinen fiyat) | karar barının kapanışından; aşağıdaki not |
| 3 | bar içi sıra | 24 saat tutma, bar içi çıkış yok | stop yalnız sonraki barlarda, dolum `min/max(open, stop)` (boşluk = kötü taraf) |
| 4 | üst zaman dilimi | SMA200 00:00 kapanışlarından, o günün kapanışı dahil (00:00'da bilinir) | TSMOM / 72h getiriler saatlik ızgarada |
| 5 | kayan pencereler | `z`, `rolling` hep geçmişe; tüm seriye `rank / fit` yok | aynı; setup `_recent` `shift(1)` ile [j−12, j−1] |
| 6 | negatif kaydırma | `shift(-…)` yalnız etiket / PnL'de (`fwd`, `trend_long_daily`) | aynı |
| 7 | resample etiketleri | üretim yolunda yok (`raw_traits_daily` yalnız alt evren üyeliği, ay başından önceki günler) | yok |
| 8 | sinyal → yürütme aynı bar | karar 00:00, pozisyon 00:00 → 01:00 barından itibaren tutuluyor | girişte aynı bar kapanışı (not) |
| 9 | sonradan listelenen veri | evren sabit BTC/ETH/SOL | aynı |
| 10 | döngü dışı tüm-dönem durumu | yok (test 3 bunu yakalıyor) | yok |
| 11 | giriş barında çıkış | yok | stop taraması `e + 1`'den başlıyor |
| 12 | önbellek / yarım bar | paper: yalnız kapanmış bar (`o + H <= now`), append-only | aynı (`merge keep="first"`) |

**Not (K2C4, madde 2/8):** giriş, kararı üreten barın tam kapanış fiyatı. Bu fiyat karar anında bilinir (geleceği görme değil), ama emir o anda
verilemez. Bedeli kaydırma testinde ölçüldü: 1 saat gecikme işlem başı −28 bps, Sharpe 1.50 → 1.36. Gerçekçi beklenti ~1.35–1.4.

**Küçük bulgu (yalnız kuru simülasyon):** `DryBinance.sync_time` bir aralıktaki funding'i, aynı aralıktaki stop / limit dolumlarından önce, aralık
başındaki pozisyonla kesiyor. Yürütücü 00:03–00:58 arasında 5 dakikada bir, diğer saatlerde saat başı (:02) çalışıyor. Bu yüzden yalnız 07:02–08:02
(ve 15:02–16:02, 23:02–00:03) aralığında stop olursa o ödeme fazladan sayılıyor. Etki ≤ bir funding ödemesi. Araştırma ve paper defterinde böyle bir
sorun yok; düzeltme gerekirse sırayla (dakika barı → funding) işlenmeli.

## 2. Kesme testleri (yeni, mutasyonla doğrulandı)

| test | ne kesiliyor | mutasyon (kasıtlı hata) | sonuç |
|---|---|---|---|
| `test_crowd_research_weights_use_inputs_only_after_they_are_known` | araştırma CROWD çerçevesinin ham girdileri, bir günün 24 saati + 1 saat | metrics +5 dk kaydırması kaldırıldı | geçiyor; mutasyon yakalandı |
| `test_crowd_paper_frame_is_causal` | paper store'u (sentetik) T'de | kapanış `kline[t − H]` yerine `kline[t]` | geçiyor; mutasyon yakalandı |
| `test_k2c4_closed_trades_do_not_change_when_data_grows` | K2C4 girdileri 2024-06'da ve 2025-06'da biter | giriş fiyatına tüm-dönem ortalaması karıştı | geçiyor; mutasyon yakalandı |

Bunlar 2026-10-19 testlerinin (K2C4 dizileri / kararlar, money_flow) üstüne geliyor. Daha önce açık kalan: araştırma CROWD testi ham girdiyi değil,
hazır çerçeveyi kesiyordu.

## 3–4. Canlı API ↔ Vision arşivi (replay + mutabakat)

Araştırma Binance Vision dosyalarını, paper canlı API'yi okuyor. Sunucu durumu 2026-10-30 02:30 yedeğinden; Vision günlük dosyaları 2026-10-15 → 10-28
(`data/snapshots/vision_recon_20261030`). Her Vision satırı için paper'ın "Vision zamanı + kayma"da sakladığı değerle göreli fark:

| seri | kayma | medyan fark | en büyük fark | sonuç |
|---|---|---|---|---|
| L/S oranı (5m), 3 coin | **+5 dk** | 1.1–1.4e-4 | 2.5–2.9e-4 | API 4 haneye yuvarlıyor; diğer kaymalarda medyan 1e-3+, en büyük 5–13 % |
| 1h kapanış | **0** (açılış damgası) | 0 | 0 | 312/312 birebir |
| OI 1h | **0** | 2.6–2.9e-4 | 2.6–23 % (tek tük Vision donması) | ±1 saatte medyan 1.4–1.9e-3 |

Araştırmanın varsayımları (oran create_time + 5 dk, mum açılış + 1 saat, OI kendi damgası) canlı veriyle aynı.

**Karar replay'i:** paper çerçevesi, ileriye dönük oran ve kapanışlar Vision'dan alınarak yeniden kuruldu ve günlük kararlar yeniden hesaplandı:
**45/45 karar (yön ve ağırlık) paper'ın canlıda kaydettiğiyle aynı**, z24 farkı en çok 0.0009.

**Yayımlanma gecikmesi** (2026-10-30 20:00–20:11, 15 sn yoklama): damgası T olan 5m oran / OI satırı API'de T + 1.5–3.6 dk'da görünüyor. Araştırma onu
T'de biliniyor sayıyor, yani 2–4 dakika iyimser. CROWD'da 2 saatlik gecikme bile bedava (kaydırma testi). K2C4 OI'yi yalnız setup'ta önceki barlardan
okuyor, bu yüzden etki yok. Paper zaten yalnız o anda gelmiş satırları kullanıyor.

## Başlangıç bağımsızlığı (2026-10-31; freqtrade `recursive-analysis` fikri, `tests/test_start_independence.py`)

Kesme testleri verinin sonunu kesiyordu. Bunlar başlangıcı kesiyor: başlangıca bağlı bir gösterge (genişleyen / ewm / birikimli durum, kısa
`min_periods`) paper'da araştırmadan sessizce farklı çıkar, çünkü paper daha kısa bir seed'le başlıyor. Isınma süreleri: z 90 gün + 24 s; SMA rejimi 200 gün;
K2C4 72 s z 90 gün + 72 s, TSMOM 56 gün.

| test | sonuç | mutasyon |
|---|---|---|
| araştırma CROWD çerçevesi 2022-01 ve 2022-09 başlangıçla | 201 günden sonra z24 ve ağırlıklar aynı | SMA rejimi genişleyen ortalama → yakalandı |
| paper seed'i (oran 105 gün, mum 241 gün) | START'tan itibaren uzun geçmişle aynı karar | oran seed'i 60 gün → yakalandı |
| K2C4 dizileri ve işlemleri 2023-01 ve 2024-01 başlangıçla | 231 günden sonra (paper seed uzunluğu) diziler ve işlemler aynı | z ortalaması genişleyen → yakalandı |

Paper seed'leri ısınmaya yetiyor (CROWD oran 105 ≥ 91 gün, mum 241 ≥ 200 gün; K2C4 231 ≥ 93 gün).

## 5. Bakılmayanlar

- Gerçek borsa dolumlarıyla mutabakat: canlı işlem yok (kuru mod). Kuru dolum modeli ↔ paper bacakları `tools/live_vs_paper.py` ile izleniyor.
- K2C4 paper ↔ Vision karar replay'i: Coinbase / spot girdileri Vision'da yok. Paper K2C4 bu dönemde hiç işlem açmadı; girdi paritesi
  `k2c4_features_parity.py` ile araştırmada doğrulanmıştı.
- Alt-coin bacakları (ext): ana satırda değiller.

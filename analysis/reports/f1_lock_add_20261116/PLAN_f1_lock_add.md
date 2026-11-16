# CROWD-F1 dinamik kâr koruma ve kârdayken ekleme — ön kayıt (2026-11-16, sonuçlardan önce)

Kullanıcı (canlı ilk gün sonrası): "+%3 kârdayken bir anda geri verip giden pozisyonlar oldu; dinamik kâr koruma ve ekleme mantıklı olan."
Daha önce reddedilenler (tekrarlanmıyor): günlük 2σ sabit kâr al (R3, loss_postmortem_20261018), 8/12/16/20 saatte çıkış, "gerekçe bozuldu"
çıkışları (smart_exits), zaman dilimli giriş (small_capital_20261109 dilimler). Burada test edilen ikisi yeni: **pozisyon girişinden ölçülen,
kârla devreye giren iz süren kilit** ve **kârdayken bir kez ekleme**. Canlı ayara dokunulmaz; geçen varyant en fazla PAPER-İZLEME olur.

## Taban ve veri
- Taban: CROWD-F1 (eşik 0.75), `research_core.crowd(0.75)` günlük kitabı (maker modeli, REAL_USDT_BNB), BTC / ETH / SOL, coin başına W/3.
- Saatlik O/H/L/C: `data/snapshots/refresh_20261014/historical/{BTC,ETH,SOL}USDT_1h.parquet`; funding `fund_hourly` (crowd_context_all).
- σ: coin'in 00:00 → 00:00 günlük getirilerinin önceki 30 günlük std'si (en az 20), karar anında bilinen (R2/R3 ile aynı tanım).
- Epizot: aynı işaretli, sıfır olmayan F1 hedefinin kesintisiz günleri. Epizot girişi = ilk günün 00:00 kapanışı; σ epizot başında sabitlenir.
- Dönemler `research_core`: seçim 2022-03 → 2025-10 (yarılar 2024-01), test 2025-11 → 2026-10-14.

## Varyantlar (6, sabit; sonradan parametre taraması yok)
Kilit, `exit_sim.exit_path`'e eklenen **devreye girme eşiği** ile çalışır: iz süren stop ancak en iyi kapanış girişten ≥ aktivasyon kadar
lehimize gittikten sonra kurulur; stop seviyesi en iyi kapanış − iz mesafesi, `floor` ile girişin altına inmez (kâr eden pozisyon zarara dönmez).
Stop yalnız kapanmış barlardan sonra hareket eder; dolum seviye ya da boşluk varsa bar açılışı.

| ad | kural |
|---|---|
| LOCK_EP_1 | Epizot düzeyi: aktivasyon +1σ, iz 1σ, taban giriş. Kilit tetiklenince epizot bitene kadar düz; yeni epizotta normal. |
| LOCK_EP_2 | Epizot düzeyi: aktivasyon +2σ, iz 1σ, taban giriş. Aynı yeniden giriş kuralı. |
| LOCK_DAY_1 | Gün düzeyi: referans her 00:00 kapanışı; aktivasyon +1σ, iz 1σ, taban giriş; tetiklenince günün kalanı düz, ertesi 00:00 F1 normal. |
| ADD_EP_1 | Epizot düzeyi: saatlik kapanış girişten ilk kez ≥ +1σ lehimize olunca taban boyutun %50'si eklenir; ek, epizot bitene kadar tutulur. Epizot başına bir ek. |
| ADD_EP_1_LOCK | ADD_EP_1 + tüm pozisyona (taban + ek) LOCK_EP_1 kilidi. |
| ADD_DAY_1 | Gün düzeyi: o günün 00:00 kapanışından ilk kez ≥ +1σ lehimize olunca %50 ek; ek ertesi 00:00'da kaldırılır. |

Maliyet: tabana göre fazladan her işlem taker. Gün içi ek ve kilit çıkışı `fallback` (5 bps); kilit çıkışına ayrıca `exit_sim.STOP_SLIP` (5 bps).
00:00'daki farklar (kilit sonrası yeniden giriş, ekin kaldırılması, tabanın kapattığı pozisyonun zaten düz olması) her iki tarafta `fallback`
ile hesaplanır. Funding saatlik, tutulan pozisyon üzerinden. Varyant = taban günlük kitap + saatlik fark kitabı (R2/R3 yöntemi, saatlik O/H/L ile).

## Karar ölçütü (protokol 2026-10-23, madde 3 "katman / çıkış")
- Ölçüt **Sharpe kazancı** (ölçekten bağımsız; ekleme maruziyeti artırdığı için ham net kazanç kaldıraç etkisi taşır): `research_eval.overlay_paired_gain`
  eşleştirilmiş blok bootstrap, tüm dönem (seçim + test tek havuz). PAPER-İZLEME: P(Sharpe kazancı ≤ 0) ≤ 0.10 **ve** seçim yarıları ile testte
  Sharpe kazancı ayrı ayrı ≥ 0 **ve** altı varyant içinde Benjamini–Hochberg q ≤ 0.20. Aksi RED. Net puan kazancı ikincil olarak raporlanır.
- Altı test p ≤ 0.10'da: hiçbir etki yokken en az bir yanlış geçiş olasılığı ~%40'tır; BH bunu sınırlar, geçen varyant yine yalnız paper'a gider.
- Ek rapor (karar değil): maks. DD, en kötü gün, tetiklenme sayıları, `research_core.contribution` (her bacağa ve üçlüye ekleme), trial ledger.

## Betimleyici bölüm (karardan bağımsız)
F1 epizotlarında (coin başına): girişten en iyi lehte hareket (σ ve %), epizot sonu getirisi; +1σ ve +%3'e ulaşanların kaçı daha düşük / zararla
bitti, ortalama geri verilen; toplam F1 kârının ne kadarı +1σ'yı görüp daha da yükselen epizotlardan geliyor.

## Canlı boyutta uygulanabilirlik
Canlı: yalnız SOL, ~9.5 $ taban (0.13 SOL), kaldıraç yok, kullanıcı tavanı ~10 $. Her varyant için 20 $ hesapta SOL'da dolar ek / toplam boyut
ve Binance 5 $ minimumu raporlanır; %50 ek ≈ 4.75 $ < 5 $ ve taban + ek ≈ 14 $ > 10 $ tavan: ekleme varyantları bugünkü canlı boyutta
uygulanamaz, geçerlerse bile önce taban küçültülmeden canlıya giremez (kullanıcı kararı).

## Nedensellik
Tüm kararlar yalnız kapanmış saatlik barlar ve karar anındaki σ ile. Araç testleri: kilit seviyesi bir sonraki bara kadar değişmez; geleceğe ait
fiyat bozulunca geçmiş kararlar değişmez (kaydırma testi).

Araç: `tools/f1_lock_add.py`; testler `tests/test_f1_lock_add.py`; `tools/exit_sim.py` aktivasyon / taban eki ve testi.
Çıktı: `analysis/reports/f1_lock_add_20261116/RESULTS_f1_lock_add.md` + `raw/f1_lock_add.json`.

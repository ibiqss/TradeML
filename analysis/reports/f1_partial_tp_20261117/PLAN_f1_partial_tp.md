# CROWD-F1 kademeli kısmi kâr al — ön kayıt (2026-11-17, sonuçlardan önce)

Kullanıcı (canlı 2. gün): "kayıp +1 +2 basamak basamak hedef koysak; hedef fiyat yok değil mi bizim".
Betimleme (2026-11-17, F1 anatomisi): SOL günlerinin %30'u gün içinde +%1 görüp zararla kapanıyor; zararla biten epizotların %46'sı önce +%3 görmüş;
ama SOL kârının tamamı 10+ günlük 23 koşudan geliyor.

Daha önce reddedilenler (tekrarlanmıyor): günlük 2σ'de **tamamını** kâr al (R3, loss_postmortem_20261018), iz süren kâr kilidi ve kârdayken ekleme
(f1_lock_add_20261116, 0/6), smart_exits, saatli çıkışlar. Burada yeni olan: **pozisyonun bir kısmını borsada bekleyen limit hedeflerle kademeli
kapatmak, kalanını F1 kuralına bırakmak**. Canlı ayara dokunulmaz; geçen varyant en fazla PAPER-İZLEME olur.

## Taban, veri, dönemler
f1_lock_add ile aynı: `research_core.crowd(0.75)` günlük kitabı (REAL_USDT_BNB, maker modeli), BTC / ETH / SOL, coin başına W/3; saatlik O/H/L/C
`refresh_20261014/historical/{coin}USDT_1h.parquet`; funding `fund_hourly`; σ = önceki 30 günün 00:00→00:00 getiri std'si (en az 20), karar anında
bilinen; epizot = aynı işaretli sıfır olmayan F1 hedefinin kesintisiz günleri, giriş = ilk günün 00:00 kapanışı, σ epizot başında sabit.
Dönemler `research_core`: seçim 2022-03 → 2025-10 (yarılar 2024-01), test 2025-11 → 2026-10-14.

## Varyantlar (6, sabit; sonradan parametre taraması yok)
Hedefler referans fiyattan lehimize mesafede **reduce-only limit** emirler; giriş anında kurulur, kapanan pay o kapsam bitene kadar geri alınmaz.
Dolum: barın yükseği (long) / düşüğü (short) seviyeye değerse; fiyat seviye ya da bar açılışı seviyeyi aştıysa açılış (lehimize boşluk).
Aynı barda birden çok seviye değerse hepsi dolar. Kalan pay F1'in normal kararıyla yönetilir (F1 boyutu epizot içinde değişirse kalan oran korunur).

| ad | kapsam | kural |
|---|---|---|
| TP_EP_3 | epizot | +1σ'de 1/3, +2σ'de 1/3 kapat, son 1/3 epizot sonuna kadar |
| TP_EP_H1 | epizot | +1σ'de 1/2 kapat |
| TP_EP_H2 | epizot | +2σ'de 1/2 kapat |
| TP_EP_3_PCT | epizot | +%2'de 1/3, +%4'te 1/3 kapat (sabit yüzde; kullanıcının "+1 +2 basamak" ifadesinin yüzde okuması) |
| TP_DAY_3 | gün | referans her 00:00 kapanışı; +1σ'de 1/3, +2σ'de 1/3; ertesi 00:00 F1 tam boyuta döner |
| TP_DAY_H1 | gün | aynı referans; +1σ'de 1/2; ertesi 00:00 tam boyut |

Maliyet: hedef dolumu `maker` (bekleyen limit); 00:00'da geri tam boyuta dönüş ve tabanın farkları `fallback` (taker 5 bps), iki tarafta aynı.
Funding saatlik, tutulan pozisyon üzerinden. Varyant = taban günlük kitap + saatlik fark kitabı (f1_lock_add yöntemi).

## Karar ölçütü (protokol 2026-10-23 "katman / çıkış"; f1_lock_add ile aynı)
Sharpe kazancı, `research_eval.overlay_paired_gain` eşleştirilmiş blok bootstrap (tüm dönem). PAPER-İZLEME: P(kazanç ≤ 0) ≤ 0.10 **ve** seçim yarıları
ile testte Sharpe kazancı ayrı ayrı ≥ 0 **ve** altı varyant içinde BH q ≤ 0.20. Aksi RED. İkincil (karar değil): toplam getiri, maks. DD, en kötü gün,
dolum sayıları, üçlü portföye etkisi, yalnız SOL Sharpe. Trial ledger'a 6 satır (`f1_partial_tp_v1`).

Beklenti (önceden yazılı): tam kâr al (R3) ve kilit zararlıydı; kısmi hedef tabanla tam kâr al arasında bir karışım olduğundan getiriyi düşürmesi,
DD'yi biraz azaltması, Sharpe'ı tabana yakın ya da altında bırakması beklenir. Geçerse sürpriz sayılır ve yine yalnız paper'a gider.

## Canlı boyutta uygulanabilirlik
Canlı: yalnız SOL, G bacağı, ~10 $ (0.14 SOL), adım 0.01 SOL. 1/3 ≈ 0.05 SOL ≈ 3.4 $; yürütücü reduce-only emirleri 5 $ minimum kontrolüne
sokmuyor (borsa kuralı ayrıca doğrulanır). Raporlanır.

## Nedensellik
Hedef seviyeleri yalnız giriş fiyatı ve giriş anındaki σ ile; dolum yalnız o barın O/H/L'si ile. Testler: gelecek fiyat bozulunca önceki
boyutlar / dolumlar değişmez (kaydırma testi); dolum fiyatı ve boşluk kuralı; gün kapsamında ertesi gün tam boyut.

Araç `tools/f1_partial_tp.py` (f1_lock_add yükleyicilerini kullanır), testler `tests/test_f1_partial_tp.py`.
Çıktı `analysis/reports/f1_partial_tp_20261117/RESULTS_f1_partial_tp.md` + `raw/`.

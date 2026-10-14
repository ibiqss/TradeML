# Keşif kapısı refaktörü — sonuçlar (2026-10-14)

Plan: PLAN.md (commit 1cb4597e, simülasyondan önce). Dal `research/gate-refactor-20261014`. Ham: gate_audit.json, gate_inventory_full.json,
gate_power_study.json, gate_power_posthoc.json (SONRADAN), rare_event_extension.json (+ defter csv).

## Faz 1 — kapı envanteri (tools/gate_audit.py)
- Regex taraması 919 eşik satırı (tools 97, analysis/strategy_factory 759 — çoğu eski short_70k/sideways laboratuvarları, research 38).
  Sayım eşiği değerleri: 20 (53 yer), 30 (17), 80 (20), 100 (9), 10 (17).
- Bu kampanyada adayı fiilen öldüren kapılar: indicator_sweep'te hiçbir hücre alpha t ≥ 2'ye ulaşmadı (gerçek zayıflık);
  combo A'da tek bağlayıcı kapı BH q ≤ 0.10 (S8 diğer bütün kapıları geçiyordu); crowd_5m'de maliyet (11/12 seçimde net ≤ 0);
  lessons40'ta net > 0 ve t ≥ 2. "≥ 100 işlem" yalnız tools/intraday_engine.works ve atlas'ta (≥ 100 gün) — sonuç üretmemişti.

## Faz 2 ve 6 — güç ve yanlış keşif (1000 çekiliş, 500 kampanya; gerçek getiriler + sentetik sinyal)
| gerçek Sharpe | ESKİ keşif (seçim t ≥ 2) | ESKİ tam (+ test > 0) | YENİ keşif (z ≥ 1) | YENİ doğrulama SUPPORTED / keşfedilen | yalnız teyit, 2 y ileri / keşfedilen |
|---|---:|---:|---:|---:|---:|
| 0 | 0.066 | 0.031 | 0.465 | 0.086 | 0.030 |
| 0.5 | 0.207 | 0.120 | 0.675 | 0.230 | 0.135 |
| 1.0 | 0.519 | 0.403 | 0.869 | 0.471 | 0.334 |
| 1.5 | 0.763 | 0.712 | 0.958 | 0.632 | 0.596 |
| 2.0 | 0.943 | 0.915 | 0.994 | 0.808 | 0.773 |
Karıştırılmış etiket (Sharpe 1 enjeksiyonu, zincir kaydırılmış sinyali görüyor): ESKİ tam 0.020, YENİ tam 0.001 — null ile aynı.

20 ailelik kampanya (2 gerçek Sharpe 1.0 + 18 null):
| | FWER | FDR | gerçek tespit |
|---|---:|---:|---:|
| ESKİ tam | 0.34–0.39 | 0.23–0.26 | 0.43 |
| YENİ, doğrulama SUPPORTED şart, 2 y teyit (ön kayıtlı) | 0.006 | 0.006 | 0.08 |
| YENİ, doğrulama yalnız FAILED'i durdurur, 2 y (SONRADAN) | 0.006 | 0.005 | 0.13 |
| YENİ, aynı, 3 y (SONRADAN) | 0.004 | 0.004 | 0.17 |
Tamamı null kampanyada FWER: ESKİ 0.41–0.44, YENİ 0.01–0.03.

Olay ailesi (~44 olay, ~41 küme): kenar 100 / 200 / 400 bps → ESKİ combo kuralı 0.13 / 0.42 / 0.89; "≥ 100 işlem" 0.00 her seviyede;
YENİ keşif 0.54 / 0.87 / 1.00, korunan (DISCOVERED + UNDERPOWERED) 0.87 / 0.97 / 1.00; YENİ tam (2 y teyit) 0.12 / 0.39 / 0.84; null'da 0.005.

## Faz 5 — nadir olay ekleri (tools/rare_event_extension.py)
| aday | olay / küme | ort. net (medyan) bps | küme t | en iyi 1 / 3 / 5 küme çıkınca | rejim eşli null p |
|---|---|---|---:|---|---:|
| sıkışma kırılımı N20 | 57 / 21 | +881 (−408) | 1.31 | +291 / −87 / −268 | 0.005 |
| zorunlu satış sonrası long 72s | 388 / 192 | +65 (+64) | 1.26 | +53 / +36 / +22 | 0.005 |
Sıkışma kırılımı birkaç büyük kümeye bağlı (en büyük küme toplamın %68'i). Zorunlu satış tepkisi geniş tabanlı ama güçsüz:
eski tarama "tekrarlamadı" diye bırakmıştı; yeni sınıflandırmada UNDERPOWERED olarak korunur.

## Okuma
Kapı tasarımı keşif duyarlılığını belirgin artırıyor ve nihai yanlış kabulü %40 civarından %1–3'e indiriyor; ama Sharpe 1 civarı bir
stratejiyi kontrollü yanlış kabulle TEYİT etmek bilgi miktarıyla sınırlı: tek aday için 2 yıllık ileri veride teyit gücü ~%33, 3 yılda ~%40.
ESKİ zincirin %43'lük "tespiti" %23–26 FDR ve tekrar kullanılmış test penceresiyle geliyordu. Kapı mimarisi bilgi yaratmaz; yanlış kabulü
kontrol ederken güç ancak daha uzun/çok varlıklı/çok borsalı bağımsız veriyle artar.

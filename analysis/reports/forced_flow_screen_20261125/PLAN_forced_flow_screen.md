# Zorunlu akış / kural kaynaklı olaylar — HIZLI ELEME planı (2026-11-25, fiyat verisi indirilmeden)

Durum: **ELEME, kanıt değil.** Amaç çok aileyi ucuza taramak. Elemeyi geçen aile ayrı bir ön kayıtla (yön ve ufuk sabit, tam maliyet,
stop, kapılar) yeniden test edilir; eleme sonucu tek başına paper / canlı kararı değildir.
Kaynak: Binance CMS arşivleri (`data/snapshots/announcements_20261125`, `data/snapshots/binance_cms_20261125`; id ile tekilleştirilir).
Dönem 2022-03-01 → 2026-10-14. Monitoring Tag, delist ve launchpool bu elemede yok (ayrı çalışmalarda test edildi).
Yeni listeleme / seed tag / HODLer airdrop da yok (NL çalışması; olay öncesi fiyat geçmişi yok).

## Aileler (başlık kuralı, önceden sabit)
| aile | başlık | mekanizma |
|---|---|---|
| NETUPG | "Network Upgrade" ya da "Hard Fork" | yatırma / çekme durur → arbitraj kapanır; yükseltme öncesi "hype", sonra satış |
| SWAP | "Token Swap", "Rebrand", "Migration", "Redenomination", "Contract Swap" | zorunlu dönüşüm, eski tokenın likiditesi kurur |
| LEVTIER | "Leverage & Margin Tier" (başlıkta "Delist" olanlar hariç) | kaldıraç tavanı düşer → zorunlu pozisyon küçültme |
| MARGINADD | "Margin Will Add" | coin ödünç alınabilir olur → açığa satış arzı artar |
| PERPLAUNCH | "Futures Will Launch" ve `XUSDT` perp (TradFi hariç) | açığa satış imkânı doğar; ilk günlerde funding / fiyat baskısı |
| EXPIRY | takvim: her ayın son Cuması 08:00 UTC (Deribit aylık / çeyrek vadesi) | gamma / baz kapanışı (BTC, ETH) |

Ticker: başlıktaki parantez içi tickerlar, `XUSDT` biçimi ve "Margin Will Add" sonrası büyük harfli liste; olay T anında Binance USDT
perp'i işlemde olmalı (`binance_um_1d_20261122`, X / 1000X / 1000000X). Aynı aile + aynı coin için 14 gün içindeki tekrar atılır.

## Ölçüm (her aile aynı)
- Fiyat: Vision 1h USD-M klines (olay ayı ± 2 ay) → `data/snapshots/forced_flow_screen_20261125`.
- Giriş: T + 1 saatten sonraki ilk saat açılışı. Anormal getiri AR = coin getirisi − BTC getirisi (BTC ve ETH olaylarında hedge yok),
  ufuklar 24 / 72 / 168 saat. PERPLAUNCH'ta giriş, perp'in ilk saatinden 1 saat sonra.
- EXPIRY: BTC ve ETH ham getirisi; ön pencere [Cuma 08:00 − 48 s, Cuma 08:00], arka pencere [Cuma 08:00, + 72 s].
  Kontrol: ayın son Cuması olmayan Cumalar, aynı pencereler.
- Kontrol (olay aileleri): aynı coin, girişten 7–45 gün önce ya da sonra rastgele 100 saat, aynı ufuk. p = iki yönlü
  (olay ortalaması − kontrol ortalaması), kontrol dağılımına göre.
- İstatistik: gün kümeli t, medyan, isabet, ilk yarı / ikinci yarı ortalaması. BH tüm aile × ufuk hücreleri üzerinde (betimleyici).

## Eleme kuralı (geçen → tam ön kayıtla test)
n ≥ 20, 72 s'de |ortalama AR| ≥ %1 (gidiş-dönüş maliyetinin ~5 katı), kontrol p ≤ 0.05, iki yarıda aynı işaret. Yön elemeden okunur ve
tam testte sabitlenir. Bu bir veri gözetleme adımıdır: tam test **ileri veriyle** ya da elemede kullanılmayan bir dönemle doğrulanmalıdır.

## Araç
`tools/forced_flow_screen.py` (+ `tests/test_forced_flow_screen.py`), `RESULTS_forced_flow_screen.md`, `raw/screen.json`, `raw/events.csv`.
Defter: `FFS_<aile>` (bayrak `SCREEN`).

## Değişiklik (fiyat verisinden önce, yalnız başlık ayrıştırmasına bakılarak)
- **PERPLAUNCH:** 366 duyurunun 198'inde başlıkta ticker yok ("Multiple ... Contracts"). Bu yüzden olay listesi duyurudan değil, veriden
  kurulur: `binance_um_1d_20261122`'deki her USDT perp'in ilk günü (2022-03-01 → 2026-10-14). Giriş: ilk 1h mumundan 1 saat sonra.
- **MARGINADD:** 15 duyurunun 15'inde de başlıkta ticker yok ("New Pairs"). Gövdede çoğunlukla mevcut coinlere yeni karşı para birimi
  ekleniyor (ödünç alınabilir yeni coin değil). Mekanizma zayıf → aile çıkarıldı.
- **LEVTIER:** 159 başlığın 136'sı haftalık toplu güncelleme ("Collateral Ratio ... Tiers of USDⓈ-M Perpetual Contracts"), coin belirtmiyor.
  Yalnız coin adı geçen duyurular kalır.

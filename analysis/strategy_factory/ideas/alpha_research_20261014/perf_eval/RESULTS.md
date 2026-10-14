# H1–H3 ekonomik performans (2026-10-14) — tarihsel, önceden incelenmiş veri; OOS veya teyit DEĞİL

Hipotezler: ../HYPOTHESES.md (commit 22e4dd86, araştırmadan önce). Araç `tools/alpha_perf_eval.py`; ham `alpha_perf_eval.json`,
işlem defteri `trade_ledger.csv` (her işlem: strateji, bileşen, coin, yön, giriş/çıkış, brüt, funding, net 20/40 bps, pencere).
Varyant seçimi yalnız eğitimde (2022-03-01 → 2024-07-01): alt sınırın (ortalama − 1·küme-robust SE) plato ortancası; yeni parametre/filtre yok.
"Görülmüş test" = 2024-07-01 → 2026-10-11; bu pencere ve eğitim önceden incelenmiştir.

**Maliyet varsayımları:** 20 bps gidiş-dönüş = taraf başı 10 bps (5 bps Binance USDⓈ-M VIP0 taker ücreti — dış bilgi — + 5 bps varsayımsal
kayma; spread ölçülmedi) ve 40 bps stres; gerçek funding. **Sermaye:** tek başına strateji işlem başı 1/3 özsermaye (coin başı tek
pozisyon, en çok brüt 1.0); portföy 3 eşit alt hesap (işlem başı 1/9). Saatlik kapanışla piyasa değeri, günlük defter.

## Yan yana (20 bps; tam dönem 2022-03 → 2026-10; parantez 40 bps)
| | H1 zorunlu satış (+K3) | H2 sahte kırılım (K5+K6) | H3 spot öncülüğü (K4) | Portföy (EW) |
|---|---:|---:|---:|---:|
| toplam net % | 92.7 (48.7) | 14.1 (11.0) | 74.2 (63.2) | 63.7 (45.6) |
| yıllık net % | 15.3 (9.0) | 2.9 (2.3) | 12.8 (11.2) | 11.3 (8.5) |
| Sharpe / Sortino | 0.65 / 0.57 | 0.72 / 0.24 | 1.25 / 0.80 | 1.12 / 1.09 |
| maks DD % | −41.2 (−43.6) | −3.5 | −13.3 (−14.4) | −14.7 (−15.4) |
| işlem / bağımsız küme | 388 / 192 | 41 / 32 | 98 / 67 | — |
| kazanma, PF | 0.56, 1.30 | 0.46, 1.89 | 0.56, 2.57 | — |
| ort. / medyan net bps | 64.6 / 64.2 | 99.1 / −66.1 | 176.9 / 86.7 | — |
| ort. tutma (saat) | 72 | 33 | 67 | — |
| en uzun kayıp serisi | 8 | 3 | 7 | — |
| en iyi 5 işlemin net toplam payı | 0.45 | 1.01 | 0.45 | — |
| ort. / maks sermaye kullanımı (brüt) | 0.31 / 1.0 | 0.02 | 0.07 | 0.13 / 0.89 |
| piyasa sonrası alpha %/yıl (NW t), beta | 10.0 (0.86), 0.26 | 3.1 (1.83), 0.00 | 11.2 (2.61), 0.04 | 8.1 (2.13), 0.10 |
| CROWD_MA200 ile günlük korelasyon | −0.17 | −0.11 | +0.28 | −0.08 |

Stratejiler arası günlük korelasyon: H1–H2 0.01, H1–H3 0.06, H2–H3 −0.20.

## Eğitim ve görülmüş test ayrı (20 bps: toplam % / Sharpe / maks DD / işlem başı net bps)
| | eğitim 2022-03 → 2024-07 | görülmüş test 2024-07 → 2026-10 |
|---|---|---|
| H1 | +16.6 / 0.37 / −41.2 / 42 | +65.2 / 1.06 / −19.1 / 87 |
| H2 | +8.5 / 0.84 / −3.5 / 158 | +5.1 / 0.59 / −3.5 / 62 |
| H3 | +45.5 / 1.78 / −4.6 / 289 | +19.7 / 0.79 / −13.3 / 100 |
| Portföy | +26.2 / 0.95 / −14.7 | +29.8 / 1.36 / −6.7 |

## Yıllık net % (20 bps) ve yıllık maks DD
| | 2022 | 2023 | 2024 | 2025 | 2026 (→ 10-11) |
|---|---|---|---|---|---|
| H1 | −39.7 (DD −40.8) | +47.3 (−13.0) | +60.6 (−16.5) | +18.2 (−19.1) | +14.4 (−13.0) |
| H2 | +7.4 (−3.5) | −1.9 (−1.9) | +3.9 (−0.8) | −0.9 (−2.1) | +5.2 (−2.1) |
| H3 | +5.9 (−3.2) | +21.1 (−4.1) | +26.7 (−4.4) | +8.5 (−4.7) | −1.1 (−11.9) |
| Portföy | −10.3 (−14.5) | +21.3 (−4.2) | +29.3 (−5.1) | +9.2 (−6.7) | +6.6 (−4.6) |
Aylık net % JSON'da (`monthly_net_pct_rt20`).

## Coin bazında (tam dönem, 20 bps: işlem / ort. net bps / kazanma)
| | BTC | ETH | SOL |
|---|---|---|---|
| H1 | 122 / 8.2 / 0.55 | 135 / 23.5 / 0.55 | 131 / 159.4 / 0.60 |
| H2 | 11 / 72.9 / 0.45 | 12 / 152.3 / 0.58 | 18 / 79.7 / 0.39 |
| H3 | 46 / 120.5 / 0.50 | 29 / 325.8 / 0.55 | 23 / 102.1 / 0.70 |

## Walk-forward (her yıl yalnız önceki verilerle yeniden seçim; 2023 → 2026-10; 20 bps)
| | işlem / küme | ort. net bps (küme t) | toplam % / Sharpe / DD | yıllık % |
|---|---|---|---|---|
| H1 | 318 / 159 | 119.7 (2.93) | +219.8 / 1.41 / −19.1 | 2023 +47.3, 2024 +60.6, 2025 +18.2, 2026 +14.4 |
| H2 | 31 / 27 | 48.5 (0.82) | +4.9 / 0.41 / −4.2 | −0.9, +1.8, −1.4, +5.4 |
| H3 | 100 / 68 | 115.0 (1.70) | +43.8 / 0.99 / −13.3 | +10.9, +20.9, +8.5, −1.1 |
WF 2022'yi içermez (ilk eğitim yılı); H1'in 2022 kaybı (−%40) bu tabloda yok.

## Parametre kararlılığı ve staged sınıflandırma (eğitim seçimi; doğrulama görülmüş testte — teyit değil)
| bileşen | seçilen nokta | eğitim n / küme / net bps | görülmüş test n / küme / net bps | ızgara sıra korelasyonu eğitim↔test | seçilenin test yüzdeliği | ızgaranın testte pozitif payı | staged keşif | staged doğrulama |
|---|---|---|---|---|---|---|---|---|
| K3 | (−2.5, −1, 1.5, 24) | 5 / 4 / +330 | 8 / 4 / +527 | 0.17 | 0.46 | 1.00 | DISCOVERED (z 1.59) | SUPPORTED* |
| K4 | (0.5, 1.5, 20, 72) | 40 / 27 / +289 | 58 / 40 / +100 | −0.28 | 0.31 | 1.00 | DISCOVERED (z 3.49) | SUPPORTED (z 1.79) |
| K5 | (0.5, 20, 8, 72) | 11 / 7 / +63 | 21 / 17 / +63 | 0.25 | 0.60 | 0.71 | UNDERPOWERED (z 0.44) | FAILED* |
| K6 | (−0.25, 20, 16, 24) | 5 / 4 / +367 | 4 / 4 / +56 | 0.45 | 0.56 | 0.65 | DISCOVERED (z 1.94) | SUPPORTED* |
| FS72 | sabit kural | 193 / 95 / +42 | 195 / 97 / +87 | — | — | — | UNDERPOWERED (z 0.47) | — |
\* Katlar 1–4 kümeden oluşuyor; bu doğrulama etiketleri istatistiksel olarak anlamlı değildir.

## Ekonomik uygulanabilirlik (tarihsel; işlem onayı değil)
- **H3 spot öncülüğü:** en sağlam ekonomik profil — 40 bps'te de işlem başı +157 bps, PF 2.3, DD −%14, piyasa betası ~0. Ama sermaye
  kullanımı ortalama %7 (yılda ~21 işlem), eğitimden teste işlem başı net 289 → 100 bps düştü, ızgara sırası tersine döndü (−0.28) ve 2026 negatif.
  CROWD ile korelasyon +0.28.
- **H1 zorunlu satış:** pratikte tek başına FS72 (K3'ün 13 işleminin hepsi FS olaylarıyla örtüşüyor ve birleşimde atlandı). 2023'ten beri her yıl
  pozitif ama 2022 ayısında −%40; eğitim Sharpe 0.37, net getiri çoğunlukla SOL'den. Kural 2023-09 → 2026-10 verisi görülerek önerildi →
  "görülmüş test" sonucu kural tasarımından bağımsız değildir.
- **H2 sahte kırılım:** ekonomik olarak önemsiz — sermaye kullanımı %2, 4.6 yılda +%14, medyan işlem negatif, WF ~0.
- **Portföy:** stratejiler korelasyonsuz (−0.20…0.06), CROWD ile −0.08; Sharpe 1.12, DD −%14.7, ama sermayenin ortalama %13'ü kullanılıyor.
  Tam dönem piyasa sonrası alpha %8/yıl, NW t 2.1 — çok sayıda denemenin içinden seçilmiş adaylar için düzeltilmemiş bir t.
- 20 → 40 bps: hiçbir strateji negatife dönmüyor; maliyet bu ailelerde ana risk değil.

## İstatistiksel belirsizlikler
- Bütün pencereler görülmüş; adaylar 444 adaylık bir aramadan ve daha önceki ızgaralardan seçildi → t'ler seçim yanlılığı içerir.
- Bağımsız küme sayıları: H1 192, H3 67, H2 32; K3/K6 seçilen noktalarında 4 küme.
- H3'te eğitim→test bozulması ve ızgara sıra korelasyonunun negatif olması aşırı uyum işaretidir.
- H1'in sonucu rejime bağlı (2022). FS72 kaynağında 2023-08 öncesi BTC/ETH funding'i 0 sayılıyor.
- Saatlik kapanışla piyasa değeri; mum içi stop sırası playbook motorundan (STOP/TIME) geliyor. Gerçek dolum, spread, kısmi dolum yok.
- Bu sonuçların hiçbiri teyit değildir; teyit yalnız yeni bir forward kilidiyle mümkündür.

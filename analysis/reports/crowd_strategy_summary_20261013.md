# Kalabalığa karşı strateji — bulguların özeti (2026-10-13; review için)

Evren: Binance USD-M perp BTC/ETH/SOL, veri 2022-01 → 2026-10-11 (öncesi kullanılmadı). Maliyet 10 bps/taraf + gerçek funding.
Yöntem: her çalışmada kurallar sonuçtan önce commit'lendi; parametreler yalnız **2022-03 → 2025-10** ile seçildi; **2025-11-01 → 2026-10-11**
(son 11 ay) dokunulmadan test edildi. Aynı test döneminde BTC/ETH/SOL eşit ağırlık al-tut ≈ **−33%**, son 3 ay ≈ +37%.
Hepsi keşif seviyesi; kayıtlı deney değil, canlı emir yok.

## Ana kural: CROWD_MA200
- Sinyal: Binance **global hesap long/short oranı** (`count_long_short_ratio`, metrics_5m) → 90 günlük z-skoru → 24 saatlik ortalama (z24).
- Her gün 00:00 UTC: z24 > 0.5 → **short**, z24 < −0.5 → **long**, arası düz (kalabalığın tersine). 24 saat tutulur, her gün yeniden karar.
- Taraf filtresi: işlem yönü coinin **200 günlük SMA**'ya göre konumuyla aynıysa tam boyut, tersse yarım boyut.
- Boyut: coin başına özsermayenin ±1/3'ü (brüt ≤ 1x, kaldıraçsız).
- Kod: `tools/crowd_forward.py` (`decisions()`), özellik hattı `tools/combo_context_study.py` (nedensel, 2 saat eskime sınırı).

## Sonuçlar (toplam / Sharpe / maks düşüş)
| | seçim 2022-03 → 2025-10 | test son 11 ay | son 3 ay |
|---|---|---|---|
| P1 (filtresiz) | +371% / 1.16 / −41% | +46% / 1.17 / −26.5% | +0.5% |
| **CROWD_MA200** | +364% / 1.42 / −25% | **+51% / 1.41 / −18%** | +2.7% |
| + inanç boyutu (boyut = clip(|z24|, 0.5, 1.5), ort. boyut seçimde normalize) | +450% / 1.51 / −27% | +62% / 1.52 / −20% | +2.1% |
Yıllar (CROWD_MA200, 10k → ~70k): 2022 +63%, 2023 +120%, 2024 +32%, 2025 +10%, 2026 (Eki'ye kadar) +35%.
İşlem: yılda ~133, ort. tutma ~6 gün, kazanma %39, ort. kazanç / kayıp ≈ 2.6x; ortalama brüt maruziyet 0.5x.

## Sağlamlık
- Bağımsız yeniden üretim (farklı kod): P1 +44.8%, CROWD_MA200 +51% (test).
- Parametre ızgaraları: P1 6/6, SMA filtresi 15/15, 54 zamanlama varyantının 54'ü testte pozitif.
- 1 saat gecikme, 2x maliyet, farklı karar saatleri: ayakta (+26…+50%). Fiyat geçmişinin açıkladığı kısım çıkarılınca sinyal +29% (fiyat-only +9%).
- Teşhis: SMA'ya ters kararlar riskin yarısını taşıyıp getirinin ~%13'ünü veriyor; stoplar 24h tutmada etkisiz; "kazananı koştur" ve piramit zararlı.

## Sepet (farklı kaynaklar, eşit ağırlık)
A = CROWD_MA200; B = TOP_FOLLOW (top-trader **pozisyon** L/S z 24h > 1.5 long / < −1.5 short — **testten sonra önerildi**);
C = long-only trend (TSMOM 7/14/28/56, %15 vol). Korelasyon A–B 0.00, A–C 0.44 (seçim).
A'nın riskine ölçekli EW sepet (~2x brüt): seçim (2023-03+) +133% / DD −20% (A +114% / −25%), test +56% / −19%, son 3 ay +15% (A +2.7%).

## Bilinen zayıflıklar (lütfen bunlara odaklan)
1. Tek bir 11 aylık test penceresi, ağırlıkla ayı piyasası; testte kazanç short tarafından, seçimde long tarafından geldi.
2. Test t-istatistiği ~1.1; P1'in Sharpe'ı 2023-03 → 2025-10'da 0.85 (yüksek değer 2022'den).
3. Proje boyunca yüzlerce kural denendi (aileler arası çoklu test düzeltmesi yok; önceki aday K2/C4 DSR'de anlamsızdı).
4. Kalabalık verisi yalnız Binance hesap oranı; sinyal Binance'in metrik tanımına bağımlı.
5. Simülasyon saatlik kapanışla, sabit ağırlıkla; fonlanmış motordan (run_economic_engine) henüz geçmedi.
6. 2024-08 → 2025-07 arasında −25%'lik ve 341 günlük bir zirve-altı dönem var.
7. Sunucudan ölçülen gerçek kayma ~1 bps (varsayım 5 bps), gecikme ~13 sn.

## Durum
Forward kilit defterleri (ekleme-yalnız karar günlüğü, başlangıç 2026-10-14): `crowd_forward_20261014` (etiket crowd-forward-source-20261014)
ve `basket_forward_20261014` (etiket basket-forward-source-20261014). Karar 12 ay sonra, önceden yazılı kurallarla.

## Review'dan istenenler
- Bu sinyalde gözden kaçan sızıntı (look-ahead) veya yanlılık var mı (özellikle metrics_5m zaman damgası ve z hesabı)?
- Test tek pencere; bu kanıtı güçlendirmenin en iyi yolu ne (ör. başka borsalardan kalabalık oranı, alt-dönem/blok bootstrap)?
- Kaldıraç ve boyut için makul üst sınır ne olmalı?

# NL_D10_H28 stop tasarımları — sonuç (2026-11-23)

Plan: [PLAN_nl_stops.md](PLAN_nl_stops.md) (commit 966894b3, sonuçlardan önce; DATA_SEEN). Araçlar: `tools/nl_stops_study.py`,
`tools/nl_stops_data.py`; testler `tests/test_nl_stops_study.py` (2/2). Ham: `raw/nl_stops.json`, `raw/nl_stops_daily.csv`.
Veri: `data/snapshots/nl_stops_20261123` (241 MB; 461 olayın tam 28 günlük penceresi için 1h son + 1h mark; tetik adayı günler için
1m son + 1m mark + BTC 1m; eksik dakika günü 0). İndirme doğrudan `data.binance.vision` (erişim yeniden açıldı).
Ortak dolum: `a + 0.5 × (dakika yükseği − a)`, `a = max(seviye, dakika açılışı)`; "yüksek" satırları dakikanın tepesinden dolum (sınır).

## Hüküm: 0 / 4 — hiçbir tasarım geçmedi; NL paper'a giremez (en fazla sıfır ağırlıkla kayıt)

| tasarım | Sharpe | half1 / half2 / test (%) | p | BH q | kontrol farkı / P | en kötü olay | %5 olay | çıkışlar | karar |
|---|---|---|---|---|---|---|---|---|---|
| **REF_LAST_150** (mevcut) | 1.13 | +84.7 / +138.3 / +17.7 | 0.002 | — | +291 / **0.107** | −%69 | −%54 | 333 süre / 128 stop | referans |
| S1_NO_STOP | **−0.04** | +37.4 / **−51.0** / −5.7 | 0.51 | 0.51 | −1 031 / 0.75 | **−%6 231** (COAI) | −%81 | 460 / 1 delist | RED |
| S2_MARK_150 | 1.12 | +84.6 / +137.2 / +16.7 | 0.003 | 0.006 | +286 / 0.115 | −%69 | −%55 | 333 / 128 | RED |
| S3_CLOSE_TWAP | 1.03 | +82.9 / +117.4 / +22.5 | 0.005 | 0.007 | +241 / 0.153 | −%129 | −%61 | 340 / 121 | RED |
| S4_STAGED | 0.90 | +73.5 / +127.1 / **−6.5** | 0.018 | 0.018 | +238 / 0.197 | −%93 | −%76 | 399 / 62 | RED |

"Dakikanın tepesinden dolum" sınırında (karara girmez): REF 1.09 / kontrol P 0.137; S2 1.06 / 0.150; S4 0.86 / 0.229.

## Okuma
- **Stop şart.** Stopsuz NL çöküyor: tek bir coin (COAI) 28 günde ~63 katına çıktı, short bacak −%6 231. Küçük boyut bu kuyruğu taşımaya yetmez.
- **Mark fiyatı tetiği fark yaratmıyor.** Yeni coinlerde mark fiyatı son fiyatla birlikte yükseliyor; tetikler aynı (128), sonuç REF ile aynı.
  (Fitil koruması asıl canlı CROWD'da, büyük coinlerde anlamlı; orada zaten mark tetiği kullanılıyor.)
- **Kapanış + TWAP daha kötü.** Fitili atlıyor ama gerçek kopuşlarda bir saat geç kalıyor: en kötü olay −%69 → −%129.
- **Kademeli çıkış daha kötü.** +%100'e kadar taşınan yarı, büyük yükselişlerin tamamını yiyor; test dönemi negatife dönüyor.
- **Asıl sonuç:** NL'in kenarı stop kaymasına çok duyarlı. Gerçekçi ortalama dolumda bile olgun altcoin kontrolüne karşı fark
  P 0.107 (eşik 0.10); dakikanın tepesinde 0.137, saatin tepesinde 0.381. Daha iyi bir stop tasarımı bulunamadı.
  Yani NL'in "yeni listelemeye özgü" kenarı, sıradan altcoin short'unun üstüne güvenilir bir fazla getirmiyor.

## Karar
- NL_D10_H28 paper portföyüne **girmez**. Kayıt istenirse sıfır ağırlıkla: sinyal + tetik anı 1m son / mark + emir defteri (stop kaymasının
  ileri ölçümü) — yalnız gözlem, karar değil.
- Paper üçlüsü yerine **G + 0.5 × XSM** ile ilerlenir (`gaps_20261123`: XSM ölçülen maliyetle geçti).

## Notlar
- BTCUSDT minimum notional 50 USD (exchangeInfo, 2026-11-23); `gaps_20261123` A2'deki 100 USD varsayımı yüksekti → NL'in BTC hedge'li eşiği
  ~1 667 USD olurdu. Hükmü değiştirmez.
- Kontrol grubu tasarım boyunca değişmedi (olgun altcoinler, günlük model, mevcut stop); S1'de kontrol de stopsuz koştu.

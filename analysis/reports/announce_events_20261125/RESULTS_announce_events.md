# Borsa duyuru olayları — sonuç (2026-11-25)

Plan: [PLAN_announce_events.md](PLAN_announce_events.md) (commit 1330b7d9 + değişiklik 9f8a4104, ikisi de fiyat verisinden önce).
Araç `tools/announce_events.py`, testler `tests/test_announce_events.py` (5/5). Fiyat: Vision 1h, 1091 sembol-ay → `data/snapshots/announce_events_20261125`
(sha256 manifest). Ham: `raw/announce_events.json`, `raw/events.csv`, `raw/announce_mtm.csv`. Defter: `ANN_KRW_LIST_FADE`, `ANN_CAUTION_SHORT`,
`ANN_DELIST_SHORT` (posthoc değil). Dönem 2022-03-01 → 2026-10-14. Pozisyon: coin short + BTC long, giriş T + 1 saatten sonraki ilk saat açılışı.

## Hüküm: 0 / 3 kural tüm kapıları geçti — ama iki kuralda bilgi gerçek, kayıp nedeni belli

| | olay (coin) | ort. net | medyan | isabet | brüt | funding | p (haftalık) | BH q | rastgele kontrol (p) | 2× maliyet / top5 hariç | 2024+ | kapı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KRW_LIST_FADE (72 s) | 139 (134) | **+%2.2** | +%6.3 | **%73** | +%7.3 | **−%4.8** | 0.14 ✗ | 0.22 ✗ | +%0.2'ye karşı **0.005 ✓** | +%1.9 / +%0.6 ✓ | +%1.7 ✓ | 4/6 |
| CAUTION_SHORT (7 g) | 45 (35) | +%3.0 | +%5.0 | %67 | +%6.3 | −%3.1 | **0.07 ✓** | 0.22 ✗ | +%1.1'e karşı 0.25 ✗ | +%2.7 / +%0.2 ✓ | +%1.7 ✓ | 4/6 |
| DELIST_SHORT (≤ 7 g) | 61 (61) | **−%24.7** | **+%17.1** | **%80** | −%21.4 | −%3.0 | 0.74 ✗ | 0.74 ✗ | 1.0 ✗ | ✗ | ✗ | 1/6 |

F1 ile günlük MTM korelasyonu üçünde de ≈ −0.03 (tamamen bağımsız). Eşit riskle F1'e ekleme (seçim / test, F1 yalnız 1.84 / 1.64):
KRW 1.66 / 1.52, CAUTION 2.44 / −0.02, DELIST 1.16 / 1.49 → üçü de bugünkü haliyle sepeti iyileştirmiyor.

## Okuma — ne çalışıyor, ne bozuyor
- **KRW listeleme dönüşü gerçek:** olay girişi aynı coinin rastgele saatlerini çok net yeniyor (+%2.2'ye karşı +%0.2, p 0.005), 139 olayın %73'ü
  kârda, her yıl ortalama pozitif. Duyurudan sonraki ilk saatte coin ortalama +%24 (medyan +%17) zıplıyor; biz o saati alamıyoruz ama sonrası
  geri veriyor. **Kâr fiyatta var, funding'e gidiyor:** brüt +%7.3'ün −%4.8'i funding (pompadan sonra shortlar saatlik −%2'ye varan oran ödüyor,
  ör. LPT, HYPER). Ortalamanın t'si de kalın kuyruktan düşük (CHIP −%124, XPL −%114).
- **Upbit uyarısı zayıf:** ortalama pozitif ama rastgele saatlerden ayrışmıyor (p 0.25); 2026'daki 30 olayda ortalama −%1.2. Seçim döneminde
  MTM Sharpe 1.59, test döneminde −0.45 → az olaya dayalı, kalıcı değil.
- **Delist short'u tipik olayda çok iyi, kuyrukta ölümcül:** medyan +%17, isabet %80; ALPACA hariç ortalama +%12.3. Ama ALPACA (Nisan 2025)
  delist duyurusundan sonra perp'te 20 kat sıkıştı (−%2242, funding −%96); HFT, A2Z dahil 4 olay −%50'nin altında. Spot kalkınca perp'te açığa
  satan kalabalık sıkışıyor — mekanizma iki yönlü. Sınırsız kayıp riskli bir short bu haliyle işlenemez.

## Karar
- **RED** (önceden kayıtlı kurallar). Paper kurulmaz.
- Kayda değer iki açık (her biri yeni ön kayıt ister, buradaki sonuçlarla seçilmiş eşik kullanılmaz):
  1. **KRW fade + girişte bilinen funding filtresi:** funding yükü girişte görülebiliyor (o anki oran). Mekanizma: oran zaten çok negatifse short
     kalabalık, sıkışma ve ödeme riski yüksek → atla. (Betimleyici, posthoc ve ileriye bakan: gerçekleşen funding ≥ −%5 olan 95 olayda ort. +%8.0.)
  2. **Delist short + kuyruk sınırı:** küçük sabit boyut + 1m ile ölçülmüş sert stop (örn. +%100) ya da opsiyonsuz yapıda yalnız ilk 24–48 saat.
     Stop kayması 1m veriyle ölçülmeli (NL dersinde stop kayması kuralı öldürmüştü).

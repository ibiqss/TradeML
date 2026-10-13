# Eşit ağırlık sepet — forward kilit defteri (plan, 2026-10-13'te, başlangıçtan önce yazıldı)

Durum: keşif adayı forward gözlemi; kayıtlı deney değil, canlı sinyal/emir yok, `config/pipeline_freeze.json` değişmedi.
Kaynak çalışma: analysis/strategy_factory/ideas/crowd_basket_20261013/RESULTS.md. Araç `tools/basket_forward.py`.
CROWD_MA200'ün kendi forward'ı (`crowd_forward_20261014`, etiket crowd-forward-source-20261014) ayrıca sürer; bu defter sepeti ölçer.

## Kilit
- Başlangıç **2026-10-14T00:00:00Z**; kod etiketi **basket-forward-source-20261014**; yalnız bu etiketten çalıştırılır.
- Kollar: CROWD_MA200 (kalabalığa karşı + 200g SMA), TOP_FOLLOW (top-trader pozisyon z 24h > 1.5 long / < −1.5 short — testten sonra
  önerilen kol), TREND_LONG (long-only TSMOM, %15 vol hedefi). Günlük 00:00 UTC karar, 24h, 10 bps + funding.
- Sepet EW = üç kolun günlük getirisinin ortalaması; EW_x2 = 2 × EW (~2x brüt maruziyet, CROWD_MA200 tek başına riskine yakın).
- Kararlar `decisions.jsonl`'a yalnız eklenerek yazılır; defter yalnız bu günlükten.

## Çalıştırma
```
python tools/basket_forward.py --snapshot data/snapshots/<yeni> --newdata data/snapshots/<yeni-newdata> --usdt data/snapshots/<usdtusd> \
  --log analysis/strategy_factory/ideas/basket_forward_20261014/decisions.jsonl \
  --out analysis/strategy_factory/ideas/basket_forward_20261014/ledger_<tarih>.json
```

## Karar kuralı (önceden sabit)
- 12 ay (2027-10-14): GEÇTİ = EW toplam > 0 VE EW günlük Sharpe ≥ 0.7 VE EW maks DD > −%15 (EW_x2 için −%30).
- Erken durdurma: EW maks DD ≤ −%15 → DURDUR. Ara bakış serbest, kural değişikliği yok.
- Raporlanır: kol bazında getiri ve kollar arası korelasyon (sepetin çeşitlendirme varsayımı tutuyor mu).

## Geçmiş (bilgi; kanıt değil)
Deneme koşusu 2025-11-01 → 2026-10-11: EW +25.7% (DD −10.7%), EW_x2 +53.1% (DD −20.8%); kollar A +50.4%, B +22.4%, C +2.8%.

## Ek not — beklenen davranış (2026-10-13; kural değişikliği değil)
Dış review: son 11 ayda (344 gün) CROWD_MA200'ün en iyi 5 günü çıkarılınca getiri +51.4% → +0.3%; en iyi ve en kötü 5 gün birlikte
çıkarılınca +34.2%; günlük getiri çarpıklığı +1.5 (al-tut için de en iyi 5 gün çıkarılınca −33% → −58%). Kazanç ağırlıkla çöküş aylarında,
kalabalık long iken short tarafta oluşuyor (2025-11 +12.9%, 2026-06 +16.6%); 2026-08 yükselişinde BTC/SOL long ile +9.8%.
Forward'da beklenen: aylarca düz / hafif eksi, birkaç günde büyük kazanç. Sakin dönem tek başına durdurma gerekçesi değildir; durdurma yalnız
önceden yazılı düşüş eşiğiyle. Uygulamada giriş gecikmesi, erken kâr alma veya pozisyonu gereksiz kapatma bu günleri kaçırabilir.

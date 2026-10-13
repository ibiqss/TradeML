# Kalabalığa karşı + 200g SMA — forward kilit defteri (plan, 2026-10-13'te, başlangıçtan önce yazıldı)

Durum: keşif adayı forward gözlemi; kayıtlı deney değil, canlı sinyal/emir yok, `config/pipeline_freeze.json` değişmedi.
Aday: analysis/strategy_factory/ideas/crowd_extensions_synthesis_20261013/README.md — önceden seçilen ve bağımsız doğrulanan tek
iyileştirme (P1 + 200 günlük SMA taraf filtresi, ters tarafa yarım boyut). Araç: `tools/crowd_forward.py`.

## Kilit
- Başlangıç **2026-10-14T00:00:00Z**; kod etiketi **crowd-forward-source-20261014**. Yalnız bu etiketten çalıştırılır; kural değişikliği
  yeni sürüm + yeni başlangıç demektir.
- Kural (ana: CROWD_MA200): z = Binance global hesap L/S oranının 90 g z'sinin 24 saatlik ortalaması; her gün 00:00 UTC: z > 0.5 short,
  z < −0.5 long, aksi düz; taraf coinin 200 g SMA'ya göre konumuyla aynıysa tam (±1/3 özsermaye), tersse yarım boyut; 24 saat tutma;
  10 bps/taraf ağırlık değişiminde + gerçek funding. Referans: CROWD_P1 (filtresiz).
- Kararlar ilk görüldükleri veri sonu zamanıyla `decisions.jsonl` dosyasına yalnız eklenerek yazılır; defter yalnız bu günlükten hesaplanır.

## Çalıştırma (her veri güncellemesinden sonra, etiketin worktree'sinden)
```
python tools/crowd_forward.py --snapshot data/snapshots/<yeni> --newdata data/snapshots/<yeni-newdata> --usdt data/snapshots/<usdtusd> \
  --log analysis/strategy_factory/ideas/crowd_forward_20261014/decisions.jsonl \
  --out analysis/strategy_factory/ideas/crowd_forward_20261014/ledger_<tarih>.json
```

## Karar kuralı (önceden sabit)
- Ara bakış serbest (aylık özet); kural değişikliği yok.
- 6 ay (2027-04-14): betimleyici rapor. 12 ay (2027-10-14): GEÇTİ = toplam getiri > 0 VE günlük Sharpe ≥ 0.5 VE maks düşüş > −%30.
- Erken durdurma: herhangi bir anda maks düşüş ≤ −%30 → DURDUR.
- Raporlanır: taraf (long/short) ve coin kırılımı, al-tut ve CROWD_P1 ile karşılaştırma.

## Geçmiş (bilgi; kanıt değil)
Deneme koşusu 2025-11-01 → 2026-10-11 aynı araçla: CROWD_MA200 +50.4% (maks DD −19.8%), CROWD_P1 +43.7% (−25.9%).

## Ek not — beklenen davranış (2026-10-13; kural değişikliği değil)
Dış review: son 11 ayda (344 gün) CROWD_MA200'ün en iyi 5 günü çıkarılınca getiri +51.4% → +0.3%; en iyi ve en kötü 5 gün birlikte
çıkarılınca +34.2%; günlük getiri çarpıklığı +1.5 (al-tut için de en iyi 5 gün çıkarılınca −33% → −58%). Kazanç ağırlıkla çöküş aylarında,
kalabalık long iken short tarafta oluşuyor (2025-11 +12.9%, 2026-06 +16.6%); 2026-08 yükselişinde BTC/SOL long ile +9.8%.
Forward'da beklenen: aylarca düz / hafif eksi, birkaç günde büyük kazanç. Sakin dönem tek başına durdurma gerekçesi değildir; durdurma yalnız
önceden yazılı düşüş eşiğiyle. Uygulamada giriş gecikmesi, erken kâr alma veya pozisyonu gereksiz kapatma bu günleri kaçırabilir.

# Kalabalık yaygınlığı için altcoin gerekli mi — ön kayıt (2026-10-15, sonuçlardan önce)

Soru: yaygınlık çarpanı bugün diğer 15 coinin (BTC/ETH/SOL + 13 altcoin) kalabalık z24'üne bakıyor. Sadece BTC/ETH/SOL'den (her coin için diğer 2'si)
ölçülürse aynı katkı kalıyor mu? İşlem her durumda yalnız BTC/ETH/SOL. Araç `tools/crowd_breadth_peers.py`, motor `crowd_stack_robust.Lab` ile aynı
(P3, 2022-03 → 2026-10-14, maker, merkez eşikler 1/3–2/3, çarpan 0.5/1.5).

## Karşılaştırılan
- M: maker, boyut yok
- M+BR16: maker + 15 eş coinli yaygınlık (mevcut)
- M+BR3: maker + 2 eş coinli yaygınlık (yalnız BTC/ETH/SOL)
- Aynıları + DVT60 (B bacağı için)

Raporlanan Sharpe: tüm dönem, seçim (2022-03 → 2025-10), son 11 ay (2025-11 → 2026-10-14), 2023+ .

## Karar
BR3, BR16'nın yerine geçer (altcoin verisi bırakılır) ancak BR3'ün M üzerindeki Sharpe kazancı hem tüm dönemde hem seçim döneminde BR16 kazancının
en az %75'i ise. Aksi halde BR16 (altcoinler yalnız ölçüm verisi olarak) kalır.

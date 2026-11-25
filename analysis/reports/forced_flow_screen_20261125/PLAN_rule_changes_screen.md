# Binance kural değişiklikleri — teminat oranı, kaldıraç kademesi, marjin çifti kaldırma — HIZLI ELEME (2026-11-25, fiyat verisinden önce)

Durum: **ELEME, kanıt değil** (ilk elemeyle aynı kural, [PLAN_forced_flow_screen.md](PLAN_forced_flow_screen.md)). İlk elemede bu aileler
başlıkta coin olmadığı için düşmüştü. Duyuru metinleri artık indirildi (`tools/binance_bodies.py` → `data/snapshots/binance_bodies_20261125`).
Kaynak fikir: kullanıcının paylaştığı tablo (2026-11-25). Fiyatlara bakılmadan, yalnız metin yapısı incelenerek yazıldı.

## Olaylar (metinden ayrıştırılır)
| aile | ayrıştırma | olay |
|---|---|---|
| COLL_CUT / COLL_RAISE | "Collateral Ratio (Before / After)" tablosu, coin satırları; yürürlük "from / at YYYY-MM-DD HH:MM (UTC)" | oran düşen coin = CUT, artan = RAISE |
| LEV_CUT / LEV_RAISE | metindeki `XUSDT (USDⓈ-M Perpetual Contract)` başlıkları ile tabloların sırası; ilk satırın en yüksek kaldıracı önce / sonra | tavan düşen = CUT, yükselen = RAISE; "existing positions ... will be affected" bayrağı ayrıca kaydedilir |
| MDEL | "Binance Margin will delist ..." metnindeki `X/QUOTE` çiftleri; kapanış saati | coin X (çiftin taban varlığı) |
Perp T_ann'de işlemde olmalı. Aynı aile + coin için 14 gün içindeki tekrar atılır. VIP Loan duyuruları (tablo yok) dışarıda.

## Ölçüm
AR = coin − BTC (1h açılışlar). İki pencere, ikisi de bilinen saatler:
- **PRE:** T_ann + 1 saatten sonraki ilk saat → T_eff (yürürlük). T_eff ≤ giriş ise olay PRE'den düşer.
- **POST:** T_eff'ten sonraki ilk saat → + 72 saat.
Kontrol: aynı coin, girişten 7–45 gün uzak rastgele 100 giriş, aynı pencere uzunluğu. İstatistik ve BH, ilk elemeyle aynı.

## Eleme kuralı
n ≥ 20, |ortalama AR| ≥ %1, kontrol p ≤ 0.05, iki yarıda aynı işaret. Geçen aile tam ön kayıtla (yön sabit, maliyet, stop) yeniden test edilir.
Defter `FFS2_<aile>_<pencere>` (SCREEN).

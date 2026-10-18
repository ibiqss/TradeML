# Zorunlu akışlar — ön kayıt (2026-10-18, sonuçlardan önce)

Kullanıcı: "Birileri kaybedecek ki biz kazanalım; birilerinin zorunda olacağı işlem yönlerine bakalım." Daha önce denenenler (tekrarlanmıyor): vade sonu
sonrası hafta hareketini ters çevirme, ay dönümü, ABD açılışı, ETF akışının 72 saatlik yönü, stop/likidite süpürmesi, tasfiye sonrası dönüş.
Burada üç yeni zorunlu akış var; her biri için kim, ne zaman, hangi yönde işlem yapmak zorunda önceden yazılır. Araçlar `tools/deribit_expiry_delta.py`,
`tools/forced_flow.py`. Binance perp 1h barlar (açılış zamanıyla etiketli). Maliyet: maker 2 bps/taraf (pencere işlemleri limitle), taker 10 bps/taraf ayrıca.

## Z1 — Opsiyon vadesinde hedge kapatma (Deribit, her gün 08:00 UTC, BTC ve ETH)
Kim / neden: piyasa yapıcı opsiyon deltasını perp ile hedge'ler. Deribit opsiyonları nakit kapanır (uzlaşma fiyatı 07:30–08:00 endeks ortalaması);
vadede opsiyon deltası yok olur, hedge kapatılmak zorundadır. Piyasa yapıcının vadesi gelen opsiyonlardaki net deltası D (USD) > 0 ise hedge short'tur
→ geri alım (fiyat yukarı); D < 0 ise satış.
Ölçü: `deribit_gex` envanteriyle (taker = müşteri) 07:00 UTC'de o günün 08:00 vadesindeki enstrümanlar için D = Σ piyasa yapıcı pozisyonu × BS delta × S;
DN = D / perp'in 30 günlük medyan günlük hacmi.
Test: ana pencere 07:00 → 08:00 (uzlaşma penceresi) getirisi, ikinci pencere 08:00 → 12:00. Regresyon getiri = a + c · DN (Newey-West), beklenti c > 0.
İşlem: |z(DN)| ≥ 1 günlerinde sign(D) yönünde 07:00 → 08:00. Cuma (haftalık/aylık) vadeleri ayrıca raporlanır.

## Z2 — ETF uzlaşma penceresi (BTC 2024-01+, ETH 2024-07+)
Kim / neden: spot ETF'ler NAV'ı CF Benchmarks New York referans fiyatıyla (15:00–16:00 New York) hesaplar; ihraççılar / yetkili katılımcılar
nakit yaratma-itfa işlemlerini takip hatasını azaltmak için bu pencerede yapar. Akışlar ısrarcıdır: dün giriş olduysa bugün de alım beklenir.
Ölçü: F(d−1) = önceki ABD işlem gününün toplam net akışı (Farside; d sabahı yayımlanmış) / perp 30 günlük medyan günlük hacim.
Test: pencere getirisi (15:00 → 16:00 NY, UTC'ye yaz/kış saatiyle çevrilir) = a + c · F(d−1), beklenti c > 0; sonrası 16:00 → 18:00 NY'de kısmi dönüş (c < 0).
Plasebo: aynı regresyon günün diğer 1 saatlik pencerelerinde; pencerenin katsayısı plasebo dağılımının üst %5'inde olmalı.
İşlem: |z(F)| ≥ 1 günlerinde sign(F) yönünde pencere boyunca.

## Z3 — Funding ödeme saatinden kaçış (BTC/ETH/SOL, 00 / 08 / 16 UTC)
Kim / neden: funding'i ödeyecek taraf (funding > 0 → long'lar) ödeme anından hemen önce pozisyon kapatır / hedge'ler, sonra geri açar.
Ölçü: beklenen funding = dönem içi saatlik premium index ortalaması + clamp(0.01% − P, ±0.05%) (Binance formülü; ödeme anından 1 saat önce bilinir).
Test: ödeme öncesi saat (T−1 → T) getirisi = a + c · funding, beklenti c < 0; ödeme sonrası saat (T → T+1) c > 0. Plasebo: diğer saatler.
İşlem: funding z ≥ 1 (ya da ≤ −1) iken ödeme öncesi saat −sign(funding), sonrası sign(funding).

## Dönemler ve kabul
Seçim 2022-03 → 2025-10 (Z2: 2024-01 → 2025-10, yarılar takvim yılları), son 11 ay 2025-11 → 2026-10-14. Mekanizma kabulü: seçimde beklenen işaretli c,
Newey-West t ≥ 2, son 11 ayda işaret aynı. İşlem kabulü: maker net ortalama > 0, gün kümeli t ≥ 2, iki yarı > 0, son 11 ay > 0; 3 aile üzerinde Holm ≤ 0.10.
Maliyetin büyüklüğü (bps) mekanizma katsayısının yanında raporlanır; mekanizma var ama maliyete yetmiyorsa "VAR AMA İŞLENEMEZ" yazılır.

# Dış eleştiri madde 1 + 5: kısa tutmalı kaskad dönüşü ve "Senaryo A" — ön kayıt (2026-10-19, sonuçlardan önce)

Eleştiri: likidasyon olayı sonrası V-dönüşü ilk 15 dk – 2 saatte olur; çıkış sabit süre değil, kaskadın başladığı fiyata dönüş olmalı. Gerçek dip = büyük long
tasfiyesi + OI sert düşüş + kalabalık short'a döndü (Senaryo A). Önceki ilgili sonuçlar (görüldü): LQ1b 24 s −20 / −30 bps, 4 s −28 / +6 bps; C2 (kalabalık
döndü → dönüş, OI şartı yok, 24 s) +5 / +7 bps. Araç `tools/cascade_short.py`. Olay, veri, dönemler (KURMA / TEST) LQ1b ile aynı; saatlik olay barı kapanışında
karar, giriş sonraki 5m açılışı, yol 5m barlarla (aynı barda hedef ve stop → önce stop). Yön: long tasfiyesi + düşüş → LONG; ayna → SHORT (dönüş).
Maliyet: giriş taker 5 bps; hedef limit 1.8 bps; stop / süre taker 5 bps + 1 bp.
- R1: 1 saat tut.
- R2: 2 saat tut.
- R3: hedef = olay barının açılış fiyatı (kaskad öncesi fiyat); stop = girişten hedef mesafesi kadar ters yönde; en çok 12 saat.
- R3A: R3 + Senaryo A: olay saatinde OI (kontrat) log değişim z'si ≤ −1 (kaldıraç temizlendi) ve kalabalık z ≤ 0 (long tasfiyesinde; short tasfiyesinde ≥ 0).
Boş hipotez: aynı coin / aynı ay / aynı yön rastgele 5m girişi, aynı çıkış kuralı (R3 / R3A için aynı yüzdesel hedef ve stop mesafesi), 300 tekrar.
Kabul: KURMA ve TEST'te ≥ 20 işlem, net > 0 ve rastgeleden yüksek; birleşik gün kümeli t ≥ 2; Holm 4 test. Kabul = paper adayı (16 ay).

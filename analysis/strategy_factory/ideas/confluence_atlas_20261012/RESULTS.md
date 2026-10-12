# Bilgi ailesi uyum atlası — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit 5c744c4a, sonuçtan önce). Araç `tools/confluence_atlas.py`; ham confluence_atlas.json.
Trendli bağlamda 24 819 karar noktası; 1 737 hücre ölçüldü; eğitimde 34 hücre keşfedildi; **testte geçen 0**.

- Eğitim/test işaret tutarlılığı (tüm hücreler, TREND yönü): seviye 1 %50, seviye 2 %48, seviye 3 %48 → durum tek başına (tetiksiz,
  stopsuz, sabit 72 saat) yazı-tura kadar tutarlı.
- Keşfedilen 34 hücrenin hepsi TREND yönünde (eğitim dönemi güçlü trendler içeriyor); testte 22'si hâlâ pozitif ama hepsi küçülmüş
  (en iyi: fiyat trendle + funding karşı kalabalık + Coinbase trendle, eğitim +305 → test +90 bps, t 1.55, q 0.58).
- Tekrar eden desen: "funding karşı tarafta kalabalık" (trendin tersine pozisyonlananlar funding ödüyor) + fiyat/akış trendle:
  17 keşfedilen hücrenin 14'ü testte pozitif. Tek başına (funding karşı kalabalık) ise eğitim +62 → test −35: tek aile yetmiyor.
- C4'ün durumu (fiyat karşı + perp akış karşı + OI birikim, TREND yönü) tetik/stop olmadan: eğitim −34, test +17 bps.
  C4'ün kazancı durumdan değil, durum + tetik (geri alma) + yapısal stop birleşiminden geliyor.

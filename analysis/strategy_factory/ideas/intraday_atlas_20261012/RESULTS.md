# Intraday aile atlası (5m) — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit fd3f4f44, sonuçtan önce). Araç `tools/intraday_atlas.py`; ham intraday_atlas.json.
1 449 050 karar noktası (3 coin, her 5m kapanış), 276 hücre × 2 yön × 4 ufuk = 2 200 ölçüm.

- **Keşfedilen: 0 (taker 20 bps), 0 (maker 4 bps).** Hiçbir hücre eğitimde maliyet sonrası t ≥ 3 vermedi.
- Brüt yön tutarlılığı (TAKİP, eğitim ve test aynı işaret): 15 dk %74, 30 dk %68, 1 saat %63, 4 saat %55.
  Kısa vadeli kalıplar yön olarak kalıcı ama büyüklükleri çok küçük.
- Testteki en büyük |brüt| ortalamalar 7–11 bps ve hepsi 1–4 saat ufukta (ör. büyük impuls + düşük vol, 1 saat: eğitim +3.9 → test −10.9 bps,
  işaret dönmüş). 15/30 dk hücrelerinin hiçbiri ilk 10'da değil (hepsi < 7.3 bps).
- Sonuç: 10–30 dakikalık edge'ler var ama birkaç bps; taker 20 bps'i ve maker 4 bps'i aşmıyor. Bu ölçek altyapı/ücret oyunu (market making,
  sıfıra yakın ücret, kuyruk önceliği), bizim kurulumumuzla erişilebilir değil.

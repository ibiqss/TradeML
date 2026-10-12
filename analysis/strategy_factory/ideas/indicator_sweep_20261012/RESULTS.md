# İndikatör taraması — sonuçlar (2026-10-12, keşif, kanıt değil)

Kurallar: HYPOTHESES.md (commit e745778a, sonuçtan önce). Araç `tools/indicator_sweep.py`; tablo indicator_sweep.md, ham indicator_sweep.json.
Tanı (önkayıtsız, yalnız yorum için): gross_diagnostic/ = aynı tarama maliyetsiz (funding dahil).

**Geçen: 0 / 108.** En iyi net alpha t 1.82 (RSI_MOM 1d SHORT), q 0.22.

- Zaman dilimine göre ortalama net alpha t: 1d +0.27, 4h −0.34, 1h −3.03. 1h kuralları yılda 300–1300 kez dönüyor; 10 bps/taraf
  ile yıllık %30–130 maliyet. Çok anlamlı negatifler (OBV 1h t −9.7, RSI_MOM 1h −6.8) sinyal değil, maliyet.
- Maliyetsiz: en iyi brüt alpha t 2.11 (CCI 1h SHORT, RSI_MOM 1d SHORT), BH q 0.50 — maliyet sıfır olsa da FDR'dan geçen yok.
  Brüt pozitifler hep momentum/trend ailesi (RSI>50, CCI, Keltner, EMA kesişimi); 1h olanların brüt kenarı maliyetin altında.
- Mean reversion (RSI/BB/Stoch/WillR/VWAP): net ortalama alpha t −2.37, brüt de negatif — bu üç coinde kısa vadeli dönüş yok, devam var.
- Ucuz ve en iyi aday RSI_MOM 1d (RSI(14) 50 üstü long / altı short, ~36 dönüş/yıl): iki bacak alpha t 1.6/1.8, iki yarıda da pozitif;
  ama bu, zaten test edilen günlük trend (TSMOM) ailesinin başka bir yazımı, yeni bir kaynak değil.

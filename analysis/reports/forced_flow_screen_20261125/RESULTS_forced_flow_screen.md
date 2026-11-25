# Zorunlu akış / kural kaynaklı olaylar — hızlı eleme sonucu (2026-11-25, ELEME, kanıt değil)

Plan: [PLAN_forced_flow_screen.md](PLAN_forced_flow_screen.md) (commit fb676f6d + değişiklik 23cbc71c, ikisi de fiyat verisinden önce).
Araç `tools/forced_flow_screen.py`, testler `tests/test_forced_flow_screen.py` (3/3). Fiyat: 1901 sembol-ay Vision 1h
→ `data/snapshots/forced_flow_screen_20261125`. Ham: `raw/screen.json`, `raw/events.csv`, `raw/expiry.csv`. Defter `FFS_*` (SCREEN).
AR = coin − BTC, giriş T + 1 saatten sonraki ilk saat; kontrol aynı coin, girişten 7–45 gün uzak rastgele saatler. Maliyet / funding yok.

## Hüküm: 0 / 5 aile elemeyi geçti

| aile | n | 24 s ort. | 72 s ort. / medyan | 168 s ort. / medyan | 72 s isabet (+) | kontrol p (72 s) | yarılar (72 s) | not |
|---|---|---|---|---|---|---|---|---|
| NETUPG (ağ yükseltmesi) | 10 | −%0.8 | −%1.1 / −%1.3 | −%2.8 / −%4.2 | %40 | 0.79 | −1.3 / −1.0 | n < 20; kontrol de aynı eğimde |
| SWAP (token swap / isim değişikliği) | 21 | −%1.0 | +%2.9 / −%0.6 | +%4.5 / −%5.0 | %48 | 0.07 | +8.2 / −1.8 | ilk yarının birkaç sıçraması; işaret döndü |
| LEVTIER (kaldıraç kademesi) | 22 | +%7.0 | −%0.9 / −%6.8 | +%59 / −%7.2 | %36 | 0.61 | −7.1 / +5.3 | kademe zaten pompalanan coinlere konuyor; ortalama 2–3 dev sıçrama |
| PERPLAUNCH (yeni perp, ilk saat + 1) | 537 | −%0.6 | −%1.8 / **−%8.0** | −%3.9 / **−%13.0** | %35 | 0.10 | −0.9 / −2.7 | medyan güçlü eksi, ortalamayı sıçramalar çekiyor |
| EXPIRY (ayın son Cuması 08:00, BTC/ETH) | 110 / 38 | | aylık önce −%0.24 (z −0.9), sonra +%0.07 (z −0.2) | çeyrek sonra +%0.86 (z 1.4) | | | | diğer Cumalardan ayrışmıyor |

BH q (aile × ufuk, 12 hücre): en düşük 0.12 (LEVTIER 24 s), geri kalan ≥ 0.18.

## Okuma
- **Yeni perp açılışı** en büyük ve en tutarlı desen: 537 coinin %65'i ilk hafta BTC'nin altında kalıyor (medyan −%13). Ama ortalama yalnız
  −%3.9, çünkü az sayıda coin 2–10 kat sıçrıyor. Kontrol p 0.10 sınırında: yeni coinler sonraki haftalarda da düşüyor, yani etki "açılış anı"na
  özgü değil, genel bir yeni coin düşüşü. Bu, NL çalışmasının (yeni listeleme short'u; stop kayması yüzünden RED) gördüğü aynı desen.
  Yeni bir şey değil.
- **Kaldıraç kademesi düşürme** Binance'in risk tepkisi: kademe, zaten çılgınca pompalanan coinlere konuyor. Medyan eksi, ortalama birkaç dev
  sıçrama yüzünden çok pozitif. Short'u stop'suz açmak delist / ALPACA tipi sıkışma riski taşır; n de az.
- **Token swap, ağ yükseltmesi, vade günleri:** ayırt edici bir hareket yok.
- Bu tarama zorunlu akış ailelerinden elde kalanları kapattı. Kuvvetli adaylar yine Binance uyarı zincirindeki iki olay:
  Monitoring Tag ve delist (ayrı çalışmalar).

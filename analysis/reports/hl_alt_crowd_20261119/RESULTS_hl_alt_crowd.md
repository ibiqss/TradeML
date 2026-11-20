# Hyperliquid altcoin küçük hesap kalabalığı — sonuç (2026-11-19)

Plan `PLAN_hl_alt_crowd.md` (commit e4187552, sonuçlardan önce). Araç `tools/hl_alt_crowd.py`, testler `tests/test_hl_alt_crowd.py` (commit dd951b9e).
Ham: `raw/hl_alt_crowd.json`, `raw/daily_books.csv`, `raw/panel.parquet` (görüntü × piyasa). Deneme defteri: HL_ALT_RESID, HL_ALT_RAWZ.

**Düzeltme (2026-11-19 gece, commit sonrası):** arşivde 2025-10-25 → 12-15 arası görüntü yok ve 2025 görüntüleri ~20:00'de alınmış.
İlk koşuda gecikme satır sayıyordu, boşluğun iki yanı birleşiyordu. Panel takvim gününe çevrildi (her güne en yakın tek görüntü). Düzeltilmiş
birincil: net Sharpe **0.83** (brüt 2.28), bootstrap P 0.25, yarılar (2026-06-08) 1.97 / −0.37, 20 bps −0.62, 323 gün; S1 0.56 (P 0.27);
fiyat kıyası −1.78; S2 1.86 (P 0.055, q 0.165). Brüt sönüm −1: 3.40, 0: 0.34, 1: 1.68, 2: 2.28, 3: 1.20, 4: 0.93. Hüküm değişmedi.
Aşağıdaki tablolar ilk (düzeltilmemiş) koşudur; rastgele sepet kontrolü düzeltilmiş koşuda tekrarlanmadı (bu kurguda adil değil).

**Hüküm: RED.** (En iyi olası hüküm zaten PAPER-İZLEME'ydi; koşulların çoğu sağlanmadı.)

## Veri
- 426 görüntü; fiyat = |notional| / |size|, hesaplar arası yayılım 0 (tek fiyatla işaretli; kontrol edildi).
- Evren: gün başına medyan 32 coin, toplam 72 farklı coin (BTC / ETH / SOL ve `:` piyasaları hariç). Kullanılabilir 361 gün, 2025-09-29 → 2026-11-17.
- Yayın gecikmesi ~35 saat → giriş t+2 görüntüsünde (planlandığı gibi).

## Ana tablo (net 10 bps / taraf, gecikme 2)
| | Sharpe | brüt Sharpe | yıllık | DD | bootstrap P(≤0) | %90 aralık | yarılar (2026-05-21) | BH q |
|---|---|---|---|---|---|---|---|---|
| **P artık (birincil)** | **0.66** | 2.11 | +12.8 % | −11.2 % | 0.26 | [−1.15, +2.28] | 0.30 / 0.97 | 0.31 |
| S1 ham z | 0.41 | 1.58 | +8.6 % | −11.2 % | 0.31 | [−1.10, +1.83] | 0.18 / 0.63 | 0.31 |
| fiyat-yalnız kıyas (7 g getirisi yüksek → short) | −1.58 | −0.76 | −42.7 % | −53 % | 0.94 | | −2.15 / −1.03 | |
| S2 = P − kıyas | 1.62 | | +55 % | | 0.061 | | | 0.18 |

- Bacaklar (P, yıllık): long +5.6 %, short +35.6 %. Getirinin çoğu "küçükler fazla long" coin'leri short etmekten.
- Ciro günde 0.78 → maliyet yılda ~28 puan; brüt Sharpe 2.1, net 0.66. **20 bps'de net −0.80.**
- Aylık: 2026-08 +10.7 %, 2026-06 +6.3 %, 2026-09 −5.6 %; geri kalan ±2 % içinde. İki ay toplamı taşıyor.
- F1 ile günlük korelasyon 0.00 (325 gün) — ilişkisiz olurdu.

## Sinyal sönümü (betimleyici; brüt Sharpe)
| gecikme | −1 (geleceği bilen, kontrol) | 0 | 1 | **2** | 3 | 4 |
|---|---|---|---|---|---|---|
| brüt | 3.52 | 0.26 | 1.05 | **2.11** | 1.02 | 0.00 |
| net | 1.65 | −1.05 | −0.25 | 0.66 | −0.37 | −1.37 |

Gecikme 0 (anında bilseydik) gecikme 2'den çok daha zayıf: düzgün bir sönüm yok, gecikme 2'deki tepe büyük olasılıkla gürültü.
−1 satırının yüksek olması beklenen: küçükler fiyata tepki veriyor (düşüşte alıyor), yani gelecekteki konum o günün fiyatını içeriyor.

## Diğer
- ≥ 1 M hesapları takip etmek (ne long'larsa long): net 0.76, brüt 1.87, yarılar 0.53 / 0.96 — P ile aynı büyüklükte, aynı belirsizlik.
- Şans p (rastgele beşte bir sepetler): P 0.000, S1 0.001; **ama rastgele sepetlerin medyanı −2.95** — her gün yeniden çekilen sepet çok daha fazla
  ciro yapıyor, maliyet onu eziyor. Bu kontrol burada adil değil (plan hatası); karara ağırlık verilmedi. Asıl kanıt bootstrap: P 0.26.
- Fiyat-yalnız kıyasın çok negatif olması (altlarda 7 günlük kazananı short etmek yılda −43 %) altlarda kısa vadeli **momentum** olduğunu
  gösteriyor; S2'nin güçlü görünmesinin çoğu bu negatif kıyastan. Kalabalık sinyali kıyasla ilişkisiz (ρ −0.06), yani momentumun tersi değil.

## Okuma
Hyperliquid'de küçük hesapların fazla long olduğu altları short / fazla short olduğu altları long etmek **brütte** pozitif (Sharpe ~2), F1 ile
ilişkisiz ve fiyat hareketinden bağımsız. Ama: (1) 361 günde istatistik olarak ayırt edilemiyor (P 0.26), (2) günlük ciro kazancın üçte ikisini
yiyor, 20 bps'de negatif, (3) iki ay taşıyor, (4) sönüm eğrisi düzgün değil. Altcoin tarafında F1 benzeri bir kaynak bu veride kanıtlanmadı.
Not edilecek tek iz: işaret F1 mekanizmasıyla aynı yönde (küçükler kalabalıksa karşısı) ve kazanç short bacakta. Daha yavaş dengeleme
(ciroyu düşürmek) yeni bir plan ister; bu çalışmadan türetilmiş sonradan seçim olur.

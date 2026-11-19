# H1 "Yakıt bitti" — sonuç (2026-11-19)

Plan `PLAN_f1_fuel.md` (commit 579c9f1d, sonuçlardan önce). Araç `tools/f1_fuel.py`, testler `tests/test_f1_fuel.py` (commit 0a6b9233; üçte birlik
gruplar eşit Q = 1 değerleri yüzünden sıra ile kesildi, commit sonrası düzeltme, ölçü değişmedi). Ham: `raw/f1_fuel.json`, `raw/coin_days.csv`.
Hyperliquid verisi yalnız 2025-07-30 → 2026-10-14 (ileri test penceresine dokunulmadı).

**Hüküm: DESTEKLENMİYOR.**

## Veri
707 F1 coin-günü, 148 epizot; epizotun 2. günü ve sonrası, geçerli görüntülü 393 gün. **Yakıt yarıya inmiş (Q ≤ 0.5) yalnız 27 gün.** Kalabalığın
tasfiyeye yakın küçük hesap pozisyonu bir koşunun içinde nadiren tepe değerinin yarısına iniyor; çoğu koşu bundan önce bitiyor.

## T1 (birincil): temizlenmiş günlerde F1'in ertesi gün getirisi
| | ortalama R |
|---|---|
| temizlenmiş (27 gün) | +11.1 bps |
| temizlenmemiş (366 gün) | −2.4 bps |
| fark | **+13.4 bps** (beklenen yönün tersi), %90 aralık [−78, +108], P(fark ≥ 0) 0.62 |
| yarılar (2026-05-04'te bölünmüş) | +53 / −23 |

## T2 (doz): ρ(Q, R) = −0.04 [−0.12, +0.04]; üçte birlikler (düşük → yüksek Q) +7.6 / +16.1 / −28.0 bps. Doz ilişkisi yok.

## T3 (koşunun kalanı): temizlenmiş −%0.73, temizlenmemiş −%0.18; fark −%0.55, %90 [−2.3, +1.7], P 0.34. Beklenen yönde ama gürültü içinde.

## İkincil (betimleyici)
- Büyük hesapların bizim taraftaki pozisyonu tepesinin yarısına inmiş günler (118 / 314): fark −5 bps [−70, +65]. Ayırmıyor.
- Küçük hesapların toplam kalabalık pozisyonu hiçbir günde tepesinin yarısına inmedi (ölçü tanımsız kaldı): küçük hesaplar tasfiye olsa da yerine
  yenileri geliyor (`hl_positions` S4 ile aynı).
- Kural benzetimi (aynı pencere, karar değil): F1 Sharpe 1.05 / toplam +%38.9 / DD −21.8; temizlenince çık 1.10 / +%39.0 / −21.2. Fark yok.

## Sonradan bakılanlar (kanıt değil)
Kalabalık long iken (F1 short) temizlenmiş günler −44 bps (13 gün), kalabalık "short" iken +55 bps (14 gün); SOL −43 bps (12 gün). Yön ayrımı
beklenen yönde ama örnek 12–14 gün; ön kayıtlı değil.

## Okuma
"Tasfiye yakıtı tükenince koşu zayıflar" Hyperliquid görüntüleriyle gösterilemedi. Temizlenme seyrek (27 gün) ve olduğunda F1 ortalamada kötüleşmiyor.
Bu, önceki bulguyla tutarlı: tasfiyeye yakınlık F1'in sonucunu ne gün düzeyinde (hl_cohorts C1/C2) ne de koşu içinde ayırıyor. Koşuyu bitiren şey
kırılgan pozisyonun temizlenmesi değil gibi görünüyor; Binance'teki kalabalık oranının normale dönmesi (F1'in kendi çıkışı) yeterli bilgi taşıyor
(`f1_partial_tp` / çıkış sonrası sürüklenme ölçümü: çıkıştan sonra 1–20 günde fiyat sıfır civarı).

Bu hipotez kapandı; aynı ölçünün eşik / pencere taraması yapılmaz.

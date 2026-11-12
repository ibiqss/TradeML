# Plan — tükenen yastık: erken hareket F1 günlerinde daha çok devam ediyor mu? (2026-11-12; sonuçlardan önce yazıldı)

**Soru.** `f1_win_anatomy_20261112` şu açıklamayı önerdi: perakendenin fiyata karşı alım-satımı hareketi yumuşatır; kalabalık bir tarafa dolmuşken o yönde ekleyemez, hareket uzar. Bu doğruysa, günün ilk saatlerinde kalabalığın **aleyhine** başlayan hareket, F1 günlerinde olağan günlere göre daha çok devam etmelidir. Kalabalığın **lehine** başlayan harekette böyle bir fark beklenmez (kâr alma tepkisi olağan).

**Tür.** Açıklama testi. İşlem kuralı yok, deneme defterine satır yazılmaz. Sonuç ne olursa olsun bu çalışmadan kural türetilmez.

**Görülen.** Tüm dönem görülmüş veridir. Önceki çalışmada en iyi %10 günün saatlik ortalama yolu görüldü (sonuca göre seçilmiş günler); erken harekete koşullu devam hiç ölçülmedi.

## Birim
- Coin-gün, BTC / ETH / SOL, 2022-03-01 → 2026-10-14, t = 00:00 UTC.
- **Aktif:** F1 hedefi sıfır değil (`research_core.crowd_targets`, eşik 0.75); yön s = hedefin işareti. **Pasif:** hedef sıfır; sözde yön s = −işaret(z24). Her iki grupta kalabalığın yönü −s.
- σ: günlük getirinin önceki 30 gün std'si (en az 20). σe = σ·√(e/24).

## Ölçüler (erken pencere e saat; birincil e = 4, ikincil e = 8)
- Erken: r_e = s · (c[t+e] / c[t] − 1). Durum: **ALEYHE** (kalabalığın aleyhine) r_e ≥ +0.5·σe; **LEHE** r_e ≤ −0.5·σe; arası **DÜZ**.
- Geç: r_g = s · (c[t+24] / c[t+e] − 1), ayrıca σ ile ölçeklenmiş hali r_g / (σ·√((24 − e)/24)).
- Geç pencerede kalabalık: dCROWD_g = −s · ln(oran[t+24] / oran[t+e]) (betimleyici).

## Test
Devam farkı D(grup) = ort(r_g | ALEYHE) − ort(r_g | LEHE).
**Fark-farkı:** DD = D(aktif) − D(pasif). F1'in kendi ortalama kazancı her iki durumda da var olduğu için D içinde birbirini götürür; DD yalnız "aleyhe başlayan hareket aktif günde daha mı çok sürüyor" sorusunu ölçer.
Belirsizlik: gün bloklu bootstrap (2000 çekiliş, aynı günün üç coini bir blok), %90 aralık ve tek yönlü p = P(DD ≤ 0).

**Açıklama desteklenir:** e = 4 için DD > 0, %90 aralık sıfırı dışlar ve half1 / half2 / test dönemlerinin en az ikisinde DD > 0. Ölçeklenmiş getiriyle de aynı işaret. Aksi "desteklenmiyor"; aralık sıfırı içeriyor ama işaret tutarlıysa "belirsiz" yazılır.
e = 8 ikincil olarak raporlanır; kararı değiştirmez.

## Ek tablolar (betimleyici)
- Altı hücre (aktif / pasif × ALEYHE / DÜZ / LEHE): n, ortalama r_e, ortalama ve medyan r_g, pozitif payı, dCROWD_g.
- Doz-tepki: |z24| dilimleri (0–0.375, 0.375–0.75, 0.75–1.5, 1.5+) için D; açıklama doğruysa dilimle birlikte artmalı.
- Coin bazında DD.
- En iyi 5 gün çıkınca DD (tek bir haftaya dayanıp dayanmadığı).

Araç `tools/f1_cushion.py`, testler `tests/test_f1_cushion.py`. Çıktı `raw/f1_cushion.json`, `raw/coin_days.csv`.

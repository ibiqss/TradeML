# K2/C4 yeniden ölçüm — sonuçlar (2026-10-12, review düzeltmeleri sonrası; keşif, kanıt değil)

Plan: PLAN.md (commit c89fd0ef, sonuçtan önce). Araç `tools/k2c4_reeval.py`; ham k2c4_reeval.json. Veri düzeltmeleri commit 490b9781
(eskime sınırı, USDT/USD'li Coinbase primi), tek karar üretici/yürütme `tools/k2c4_core.py`. Kurallar ve parametreler değişmedi.
Eğitim 2022-03 → 2024-07, test 2024-07 → 2026-10. t_hafta = 7 günlük bloklara göre kümelenmiş; NW = günlük portföy (işlem başı 0.25
özsermaye) Newey-West, 14 gecikme; null = ortak cüzdanda aynı bağlamdan rastgele kararlar, aynı yürütme, 1000 çekiliş.

| set (tutma) | eğitim n / bps | test n / bps | test t_hafta | test NW t | cüzdan null payı | test BTC / ETH / SOL (n: bps) |
|---|---|---|---:|---:|---:|---|
| K2 (72h) | 24 / +420 | 33 / **+114** | 1.24 | 1.32 | 0.051 | 9: −10 · 12: +139 · 12: +182 |
| K2 (168h) | 22 / +811 | 31 / +243 | 1.54 | 1.61 | 0.007 | 9: +39 · 11: +398 · 11: +256 |
| C4 (72h) | 40 / +127 | 34 / +196 | 1.89 | 1.90 | 0.010 | 11: +34 · 12: +300 · 11: +245 |
| K2+C4 ortak (K2 72h) | 55 / +255 | 59 / +159 | 2.43 | 2.41 | 0.002 | 18: +46 · 20: +253 · 21: +168 |
| K2+C4 ortak (K2 168h) | 53 / +351 | 57 / +234 | 2.31 | 2.53 | 0.000 | 18: +71 · 19: +404 · 20: +219 |

Deflated Sharpe (test günlük portföy; deneme sayısı N için beklenen en yüksek null yıllık Sharpe ve DSR):
| set | yıllık Sharpe | N=100: null maks / DSR | N=500 | N=2000 |
|---|---:|---|---|---|
| K2+C4 (K2 168h) | 1.61 | 1.71 / 0.43 | 2.06 / 0.21 | 2.33 / 0.10 |
| K2+C4 (K2 72h) | 1.28 | 1.71 / 0.23 | 2.06 / 0.09 | 2.33 / 0.03 |
| C4 | 1.02 | 1.71 / 0.11 | 2.06 / 0.03 | 2.33 / 0.01 |

## Okuma
- Düzeltmeler K2'yi zayıflattı: 72h test +195 → +114 bps (eğitim işlem sayısı 33 → 24; Coinbase primi düzeltmesi ve eskime sınırı
  bazı kararları değiştirdi). C4 değişmedi (+191 → +196).
- Review'un coin bulgusu doğrulandı: BTC katkısı her sette zayıf (−10 … +71 bps); kazanç ETH ve SOL'den.
- Ortak cüzdanda rastgele zamanlama null'u güçlü (pay ≤ 0.01): getiri bağlamdan değil giriş zamanlamasından.
- Ama proje boyunca yapılan deneme sayısı hesaba katılınca (DSR) hiçbir set anlamlı değil: en iyisi bile N=100'de DSR 0.43.
  "Geçti" yerine doğru ifade: keşif kapılarını geçti, çoklu deneme düzeltmesinden sonra kanıt değil; karar forward'da.
- Bütün işlemler tamamlanmış (PENDING yok); işlem başı 0.25 özsermaye ile test yıllık ~%11–15 (araştırma simülasyonu, yapısal stop).

# Duyuru olayları dalga 2 — sonuç (2026-11-25, posthoc, DATA_SEEN)

Plan: [PLAN_announce_wave2.md](PLAN_announce_wave2.md) (commit 63fabb26, varyant sonuçlarından önce). Araç `tools/announce_wave2.py`,
testler `tests/test_announce_wave2.py` (3/3) + `tests/test_announce_events.py` (5/5). 1m veri: 260 sembol-ay, eksik yok →
`data/snapshots/announce_wave2_20261125` (sha256 manifest). Ham: `raw/announce_wave2.json`, `raw/wave2_events.csv`, `raw/wave2_mtm.csv`.
Defter `ANN2_*` (posthoc, DATA_SEEN). BH altı varyant üzerinde.

## Hüküm: önceden kayıtlı kurala göre hepsi RED — ama delist short'u stop'la neredeyse geçti

### B. Delist short + 1m stop
| | olay | stop | ort. net | medyan | isabet | p (hafta) | BH q | kontrol (p) | top5 hariç | 2024+ | en kötü | F1 + (seçim / test) | kapı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stop yok (dalga 1) | 61 | — | −%24.7 | +%17.1 | %80 | 0.74 | — | 1.0 | −%31.8 | −%25.4 | −%2242 | 1.16 / 1.49 | ✗ |
| **D_STOP30** | 61 | 17 | **+%8.3** | +%15.0 | %67 | **0.010** | **0.03** | ≈ 0'a karşı **0.005** | +%4.4 | +%8.2 | −%40 | 1.80 / **1.84** | **✓ hepsi** |
| **D_STOP50** | 61 | 10 | **+%10.3** | +%17.1 | %75 | **0.010** | **0.03** | +%0.5'e karşı **0.005** | +%6.4 | +%10.2 | −%57 | 1.81 / **2.05** | **✓ hepsi** |
| D_STOP100 | 61 | 6 | +%7.2 | +%17.1 | %77 | 0.13 ✗ | 0.19 | 0.005 | +%3.0 | +%7.0 | **−%117 ✗** | 1.57 / 1.61 | ✗ |
(F1 yalnız 1.84 / 1.64. F1 ile korelasyon −0.02.)

Plato kuralı üç seviyenin üçünü istiyordu; %100 stop iki kapıda kaldı. En kötü olay sınırı −%115'ti, UNFI −%117 ile 2 puan aştı (boşluklu
dolum). p de 0.13 çıktı. **Kural: RED.** Okuma: geniş stop sıkışmanın bir kısmını yine yiyor. Kenar 2024–2026'da sürüyor (2024 düz, 2025 +%17–22,
2026 +%6–8). Stop'lu iki seviyede sepete katkı test döneminde açık (1.64 → 1.84 / 2.05). Seçim döneminde ise nötr.

### A. KRW fade + funding kuralı
| | olay | ort. net | isabet | funding | p | kontrol p | olay başı fark | F1 + (test) | kapı |
|---|---|---|---|---|---|---|---|---|---|
| temel (dalga 1) | 139 | +%2.2 | %73 | −%4.8 | 0.14 | 0.005 | — | 1.52 | ✗ |
| **K1 GİRİŞ_ATLA** (24 atlandı) | 115 | **+%3.2** | %76 | −%3.9 | **0.09** | **0.005** | +%0.4 | **1.53 ✗** | 7/8 |
| K2 FUNDING_ÇIKIŞ (ort. 35 saat) | 139 | +%0.8 | %61 | −%1.0 | 0.32 | 0.29 | **−%1.4** | 1.85 | ✗ |
| K3 ikisi | 115 | +%1.4 | %63 | −%0.9 | 0.23 | 0.13 | −%1.1 | 2.46 | ✗ |

- **K1** temel kapıların hepsini geçti, yalnız sepet kapısında kaldı: F1 + K1 test Sharpe'ı 1.53, F1 yalnızken 1.64. Bilgi gerçek ve F1'den bağımsız
  (korelasyon 0.00). Ama 72 saatlik kalın kuyruklu bir short olarak sepetin oynaklığına F1'den daha fazla ekliyor.
- **K2 ters çalıştı:** funding'den kaçmak, fiyatın geri döndüğü kısmı da kaçırıyor. Funding −%4.8'den −%1.0'a indi, brüt de +%7.3'ten +%2.1'e
  indi. Funding pahalı olduğunda dönüş henüz başlamamış oluyor.

## Karar
- Önceden kayıtlı kurallar gereği **6 / 6 RED**; paper kurulmaz, kurallar değiştirilmez.
- Not edilecek bilgi: **delist short'unda kenar stop'la gerçek** (kontrol p 0.005, iki stop seviyesinde p 0.01 ve q 0.03, son iki yıl pozitif).
  Plato yalnız en geniş stop'ta, boşluklu dolum yüzünden kırıldı. Olay sayısı az (yılda ~25). Ayrıca sonuçlar görüldükten sonra tasarlandı
  (DATA_SEEN). Bu yüzden yeniden ele alınacaksa yalnız **ileri veriyle**: bundan sonraki delist duyuruları, aynı STOP30 / STOP50 kurallarıyla
  ve yeni bir ön kayıtla.

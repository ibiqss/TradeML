# Playbook grubu 2 — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/playbook2_wf.py`. Protokol `playbook_params_20261012/HYPOTHESES.md` (7335115a) ile aynı:
seçim 2022-03-01 → 2024-07-01 (plato skoru, eğitimde ≥ 30 işlem ve net > 0), test 2024-07-01 → 2026-10-11 dokunulmadan;
maliyet 20 bps, funding, saatlik stop kontrolü (çıkış min/max(açılış, stop)), aynı coinde üst üste pozisyon yok.
Stop (aksi belirtilmedikçe): LONG son 24h dibi, SHORT son 24h zirvesi. Kaynaklar: K9 = K2'nin aynası (K2 sonucu görüldü);
K10 arXiv 2601.06084 (funding ile 4h bağlam uyumu); K11 arXiv 2607.09426 (çeyrek saat açılış dengesizliği); K12 seans çalışmaları
(NYDIG 2021, Concretum); K14 funding ödeme saati (kanıt bulunamadı, ucuz test).

| kod | yön | sabit koşullar | p1 | p2 | p3 | H |
|---|---|---|---|---|---|---|
| K9 yükselişte kalabalık short'a long | LONG | TSMOM ≥ 0.5, funding z ≤ 0; tetik kapanış > önceki 4h zirve (W saat içinde); teyit taker alış 4h > 0.5 ve Coinbase primi z ≥ 0 | 72h getiri z ≤ {−0.5, −1, −1.5} | OI 72h z ≥ {0, 0.5, 1} | W {6, 12, 24} | {24, 48, 72} |
| K10 funding-bağlam uyumlu genişleme | d = işaret(24h getiri) = işaret(4h getiri) | tetik aynı mum: kapanış önceki N saatin d yönlü ucunu aşar | d·funding z ≥ {0, 0.5, 1} | d·OI 24h z ≥ {0, 0.5, 1} | N {12, 24, 48} | {12, 24, 48} |
| K11 çeyrek saat açılış dengesizliği | d = işaret(z) | her :00/:15/:30/:45 5m mumunda (taker alış − taker satış)/hacim; son M işaretin toplamı, 30 g z; karar saatlik | |z| ≥ {1, 1.5, 2} | M {4, 8, 16} | bağlam {yok, d = işaret(TSMOM), d = −işaret(TSMOM)} | {4, 8, 12} |
| K12 ABD seansı öncesi trend devamı | d = işaret(m) | karar saati p3'te; m = gün başından (00:00 UTC) getiri / günlük vol | |m| ≥ {0.25, 0.5, 1} | d·TSMOM ≥ {0, 0.25, 0.5} | saat {12, 13, 14} UTC | {4, 7, 11} |
| K14 funding ödemesi öncesi baskı | d = −işaret(funding z) | karar = ödeme saati (00/08/16) − p2; tutma = p2 + H | |funding z| ≥ {1, 1.5, 2} | öncelik {1, 2, 4} saat | bağlam {yok, d = işaret(TSMOM), d = −işaret(TSMOM)} | ödeme sonrası {1, 2, 4} |

## Geçme şartları (hepsi)
1. Test döneminde ≥ 20 işlem ve net ortalama > 0.
2. Test t (güne göre kümelenmiş), tek yönlü p; seçimi olan playbook'lar üzerinde BH q ≤ 0.10.
3. Seçilen noktanın test getirisi 81 noktanın test medyanından yüksek.
4. Zamanlama null'u (önceden kayıtlı): test döneminde bağlam koşulunu sağlayan saatlerden (K9: TSMOM ≥ 0.5, LONG; K10: işaret(24h) =
   işaret(4h) ≠ 0, yön d; K11: bağlam filtresi, yön işaret(z); K12: karar saati ve d·TSMOM ≥ p2, yön işaret(m); K14: karar saatleri,
   bağlam filtresi, yön −işaret(funding z)) aynı sayıda rastgele giriş, aynı stop ve süre, 2000 çekiliş (seed 20261012); gerçek
   ortalamaya ulaşan çekiliş payı ≤ 0.10.

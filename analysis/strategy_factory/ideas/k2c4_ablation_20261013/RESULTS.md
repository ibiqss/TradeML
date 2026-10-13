# K2/C4 bağlam katkı ayrıştırması — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit 7747f35a, sonuçtan önce). Araç `tools/k2c4_ablation.py`; ham k2c4_ablation.json. Her varyant aynı yürütmeyle
(`tools/k2c4_core.execute`), review düzeltmeli veriyle. Test = 2024-07 → 2026-10; t = 7 günlük blok; GA = 7 günlük blok bootstrap %90;
null = test döneminde aynı bağlamda rastgele kararlar, ortak cüzdan, 500 çekiliş.

## K2 (SHORT), 72 saat
| varyant | tam n / bps | test n / bps | test t | test %90 GA | BTC / ETH / SOL (test bps) | null |
|---|---|---|---:|---|---|---:|
| trend + tetik (T+TR) | 1044 / +4 | 546 / −1 | −0.02 | [−43, 47] | −25 / +34 / −11 | 0.35 |
| taban (T+P+TR) | 451 / +39 | 265 / +33 | 0.87 | [−26, 98] | +11 / +40 / +48 | 0.03 |
| taban + OI | 174 / +102 | 96 / +89 | 1.56 | [1, 183] | −25 / +184 / +82 | 0.02 |
| taban + funding | 253 / +89 | 142 / +68 | 1.31 | [−9, 155] | +48 / +112 / +50 | 0.01 |
| taban + taker | 434 / +44 | 257 / +33 | 0.83 | [−28, 98] | +13 / +34 / +52 | 0.02 |
| taban + Coinbase | 267 / +87 | 158 / +68 | 1.48 | [−2, 146] | −3 / +109 / +99 | 0.01 |
| TAM | 57 / +243 | 33 / +114 | 1.24 | [−26, 268] | −10 / +139 / +182 | 0.07 |
| TAM − OI | 164 / +84 | 95 / +43 | 0.79 | [−41, 138] | +19 / +60 / +50 | 0.07 |
| TAM − funding | 97 / +175 | 56 / +119 | 1.66 | [14, 244] | −67 / +293 / +75 | 0.02 |
| TAM − taker | 58 / +236 | 34 / +104 | 1.16 | [−29, 255] | −7 / +141 / +147 | 0.07 |
| TAM − Coinbase | 96 / +175 | 51 / +148 | 1.93 | [39, 287] | +37 / +199 / +179 | 0.01 |
| TAM tetiksiz | 57 / +167 | 34 / +76 | 1.09 | [−17, 212] | +7 / +62 / +164 | 0.13 |
Yorum (önceden sabit kural): OI **ekliyor**, taker ekliyor (fark çok küçük), funding karışık, Coinbase karışık, tetik ekliyor.
168 saat tutmada (ham dosya): OI, funding, Coinbase ve tetik ekliyor; taker karışık.

## C4 (iki yönlü), 72 saat
| varyant | tam n / bps | test n / bps | test t | test %90 GA | BTC / ETH / SOL | null |
|---|---|---|---:|---|---|---:|
| trend + tetik (T+TR) | 2049 / +17 | 1049 / +7 | 0.40 | [−21, 36] | −7 / +25 / +4 | 0.26 |
| taban (T+P+TR) | 167 / +36 | 86 / +56 | 0.88 | [−49, 158] | −10 / +169 / +51 | 0.10 |
| taban + CVD | 158 / +35 | 79 / +64 | 0.96 | [−42, 169] | −2 / +169 / +55 | 0.08 |
| taban + OI | 78 / +173 | 36 / **+210** | **2.06** | [48, 389] | +25 / +303 / +302 | 0.004 |
| TAM (CVD + OI) | 74 / +159 | 34 / +196 | 1.89 | [38, 368] | +34 / +300 / +245 | 0.014 |
| TAM tetiksiz | 145 / +26 | 72 / +26 | 0.62 | [−37, 99] | +23 / +52 / +2 | 0.26 |
Yorum: OI **ekliyor**, CVD **eklemiyor**, tetik **ekliyor**.

## Okuma
1. Trend + tetik tek başına ~0 (K2 −1, C4 +7 bps; binlerce işlem). Bağlam gerçekten gerekli; getiri trendden gelmiyor.
2. Ortak çekirdek: **trend + trende karşı hareket + OI artışı + geri alma tetiği.** OI her iki playbook'ta ve her tutma süresinde
   bilgi ekliyor; çıkarılınca getiri yarıya iniyor. Tetik de her yerde ekliyor (C4'te tetiksiz +26'ya düşüyor).
3. CVD C4'e bir şey eklemiyor (TAM ≈ taban + OI); taker K2'de neredeyse hiçbir şey eklemiyor. Bu ikisi "örneklemi küçülten" filtreler.
4. Funding ve Coinbase K2'de 72 saatte karışık (TAM'dan Coinbase çıkarılınca test daha iyi: +148, 51 işlem), 168 saatte ekliyor.
5. BTC katkısı neredeyse her varyantta zayıf; kazanç ETH ve SOL'den.
6. Uyarı: ~40 varyant aynı görülmüş veride; tablo betimleyici, hiçbir varyant "seçilmiş" sayılmaz. Sadeleştirilmiş çekirdek kural
   (trend + karşı hareket + OI + tetik) ancak yeni bir forward kaydıyla sınanabilir.

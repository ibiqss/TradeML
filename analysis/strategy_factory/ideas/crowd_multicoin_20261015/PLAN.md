# CROWD_MA200 ve varyantları 14 ek coinde — ön kayıt (2026-10-15, sonuçlar hesaplanmadan)

Amaç: Tek bulduğumuz kenarı (kalabalığa karşı + 200g SMA) en geniş uygun evrende kullanmak. Kural değişmez; yalnız coin evreni ve
crowd_variants_20261015'teki varyantlar. Görülmüş dönemler → keşif düzeyi. Araç `tools/crowd_multicoin.py`.
Daha önce (agent_xcoins_20261013) XRP/BNB/DOGE/ADA/LINK'te BASE "genellenmiyor" çıktı; bu çalışma onu tekrar etmez, genişletir ve varyant ekler.

## Evren ve veri
- A (yeni, 2020–21'den beri Binance USD-M): AVAX, LTC, DOT, NEAR, BCH, TRX, ATOM, ETC, FIL.
- B (önceki beş): XRP, BNB, DOGE, ADA, LINK.
- Referans: BTC, ETH, SOL (refresh_20261014).
- Veri: data/snapshots/xcoins14_20261015 (Binance Vision 1h mum, 5m metrics, fapi funding; 2022-01-01 → 2026-10-14),
  data/snapshots/crowd_xex_bybit14_20261015 (Bybit hesap oranı 1h). Zaman kuralları combo_context_study ile aynı (mum açılış+1s, metrics
  create_time+5dk, 2 saat bayatlık, funding saat tavanı).
- C (SUI, 1000PEPE, ARB, OP, APT, WIF) bu planın dışında; ayrı keşif.

## Kurallar
crowd_variants_20261015 tanımlarıyla aynen: BASE, CONV, Q0, INVVOL, Q0_CONV, XF, XF_INVVOL (XF'ler Bybit verisi yoksa N/A).
Motor: günlük 00:00 UTC karar, 24 saat tutma, 10 bps/taraf ağırlık değişiminde, gerçek funding.

## Dönemler
Seçim 2022-03-01 → 2025-11-01; test 2025-11-01 → 2026-10-14 (betimleyici); son 3 ay 2026-07-14 →. Bir coinin kalabalık z'si 2022-06-01'den
sonra başlıyorsa seçim dönemi kısalır ve bu işaretlenir.

## Coin kabulü (yalnız seçim dönemi, BASE ile)
Coin tek başına tam boyut: seçim Sharpe ≥ 0.7 VE seçim toplam getirisi > 0 → KABUL. Ayrıca 20 bps/taraf stres maliyetinde seçim getirisi > 0
şartı (küçük coinlerde maliyet riski). Varyantlar coin kabulünü değiştirmez (tek kural BASE).

## Portföyler (her biri eşit ağırlık 1/N, her varyant için)
- P3: BTC, ETH, SOL (bugünkü).
- PK: P3 + kabul edilen coinler.
- PALL: P3 + 14 coinin hepsi (kabul filtresi yok; seçim yanlılığının büyüklüğünü görmek için).
Her portföy, seçim döneminde P3-BASE ile aynı günlük oynaklığa ölçeklenir (risk eşitli).

## Karar
Portföy-varyant çiftleri arasından seçim döneminde risk eşitli Calmar'ı en yüksek olan seçilir (eşitlikte Sharpe). Seçilen P3-BASE'ten
farklıysa ve Calmar'ı en az %10 yüksekse sunucuda ayrı paper kaydı olarak eklenir; P3-BASE resmî forward olarak değişmeden kalır.
Ayrıca önceden kararlaştırılan paper izleme varyantları (P3 üzerinde CONV, Q0_CONV, INVVOL, XF_INVVOL) eklenir — bunlar betimleyicidir.
Raporlanan: coin bazında seçim/test/son 3 ay, yıl kırılımı, en iyi 5 gün hariç getiri, 20 bps stres; portföylerde aynısı + coinler arası
ortalama korelasyon.

## Ek (2026-10-15, ara sonuçlardan sonra, kullanıcı fikri): altcoinde BTC sinyalini izlemek
Ara sonuçta (AVAX/LTC/DOT) yalnız BASE ve varyantların coin bazında seçim sonuçları görüldü; aşağıdaki iki kural o sonuçlara göre
ayarlanmadan, parametresiz eklenir. Her altcoin için:
- BTCSIG: taraf BTC'nin z24'ünden (aynı ±0.5 eşiği), boyut altcoinin kendi 200g SMA rejimine göre (aynıysa tam, tersse yarım).
- BTCSIG_BTCREG: altcoine BTC'nin CROWD_MA200 ağırlığının aynısı (taraf ve SMA rejimi BTC'den).
Kabul kuralı aynı (seçim Sharpe ≥ 0.7, getiri > 0, 20 bps stres > 0) ama ayrı raporlanır: "BTC sinyaliyle kabul". Karşılaştırma: aynı coinde
BASE ve BTC'nin kendisinde BASE. Bu ek denemeler de seçim yanlılığı sayısına eklenir.

## Ek 2 (2026-10-15, 4 coinin BTC-sinyal ara sonucundan sonra, portföy sonuçlarından önce)
Portföy testi BTC sinyali için de yapılır:
- PB: P3 (BASE) + "BTC sinyaliyle kabul" alan altcoinler (BTCSIG_BTCREG ile; ikisinden yalnız bu, çünkü parametresiz ve BTC kuralının aynısı),
  eşit ağırlık 1/N, seçim döneminde P3-BASE oynaklığına risk eşitli.
- Asıl soru: PB, risk eşitlendikten sonra P3'ten iyi mi? Ölçüt: seçim Calmar'ı P3-BASE'ten ≥ %10 yüksek. Ayrıca raporlanır: BTC-sinyalli
  altcoin bacağının (yalnız kabul alan altcoinler, eşit ağırlık) P3 ile günlük korelasyonu ve P3'e göre regresyonundan kalan alfa (yıllık, t).
  Korelasyon > 0.8 ve kalan alfa t < 2 ise "aynı bahsin büyütülmüşü" diye raporlanır, yeni kaynak sayılmaz.

## Ek 3 (2026-10-15, kullanıcı hipotezi, tam sonuçlardan önce): kenar hangi coin özelliğiyle ilişkili?
Hipotez: küçük yatırımcı ağırlığı yüksek / hacme göre kaldıraçlı pozisyon fazla olan coinlerde kalabalık sinyali daha iyi çalışır.
Coin özellikleri (yalnız seçim dönemi verisinden, getiriden bağımsız):
- log_volume: günlük quote hacminin medyanı (log)
- log_oi: açık pozisyon değerinin medyanı (log)
- oi_to_volume: OI değeri / günlük hacim medyanı (pozisyon tutma / işlem oranı)
- crowd_long_tilt: global hesap L/S oranının medyanı (yapısal long eğilimi)
- crowd_move: log(L/S oranı) 24 saatlik değişiminin std'si (kalabalığın ne kadar hareketli olduğu)
Test: her özellik ile coin bazında seçim Sharpe'ı (BASE ve BTCSIG_BTCREG ayrı) arasında Spearman, BTC/ETH/SOL dahil tüm coinler (A+B+REF, 17;
C geldiğinde ayrıca 23); permütasyon p (10 000). 5 özellik × 2 kural = 10 test → Holm düzeltmesi. N küçük: yalnız |rho| büyük ve Holm p ≤ 0.10
ise "ilişki var" denir; aksi halde betimleyici.

## Ek 4 (2026-10-15, tam sonuçlardan önce; 7 coinlik ara sonuç görüldü)
Altcoinlerde (A+B, 14 coin) üç ek kural/portföy; hepsi P3-BASE'e risk eşitli, karar ölçütü aynı (seçim Calmar ≥ P3-BASE × 1.10), ayrıca
altcoin bacağının P3 ile korelasyonu ve P3'e göre kalan alfa (Ek 2 ile aynı yöntem).
1. DUAL (iki onay): s_btc = BTC z24 tarafı, s_own = altcoinin kendi z24 tarafı (±0.5). s_btc = 0 → 0; s_own = s_btc → tam; s_own = 0 → yarım;
   s_own = −s_btc → 0. Boyut ayrıca altcoinin 200g SMA'sına göre (aynı yön ×1, ters ×0.5). Portföy PD: P3 + 14 altcoin DUAL, filtre yok.
2. HIBETA: altcoinin BTC'ye betası (seçim dönemi günlük getirileri, OLS) ≥ 14 altcoinin medyan betası olan yarısı; kural BTCSIG_BTCREG × INVVOL
   (altcoinin kendi oynaklık çarpanı). Portföy PH: P3 + bu altcoinler, filtre yok (seçim yalnız betaya göre, strateji sonucuna bakılmadan).
3. TRAIT (kısmen veriden esinlenmiş: ölçütler 7 coinlik ara sonuçta fark edildi): seçim dönemi crowd_move ≥ 14 altcoinin medyanı VE
   oi_to_volume ≤ medyan olan altcoinler, kendi sinyaliyle BASE. Portföy PT: P3 + bunlar. Sonuç ayrı etiketlenir; kanıt sayılmaz, yalnız
   forward'da izlenecek bir coin seçme kuralı adayı olur.

# CROWD_MA200 — strateji ve risk raporu (2026-10-15)

Kaynak sayılar: `crowd_risk_report.json` (`tools/crowd_risk_report.py`), dönem 2022-03-01 → 2026-10-14. Hepsi daha önce defalarca incelenmiş
tarihte hesaplandı: **geçmiş performans, gelecek için tavan kabul edilmeli.** Bu rapor bir araştırma ve işletme planıdır, yatırım tavsiyesi değildir.

## 1. Strateji
- **Sinyal:** Binance global hesap long/short oranının coin bazında 90 günlük z-skoru; son 24 saatin ortalaması (z24).
  z24 > +0.5 → kalabalık aşırı long → **short**; z24 < −0.5 → kalabalık aşırı short → **long**; arası düz.
- **Boyut:** coin başına özsermayenin 1/3'ü; işlem 200 günlük ortalamanın gösterdiği trendin tersiyse yarım boyut.
- **Evren / zaman:** BTC, ETH, SOL; her gün 00:00 UTC karar, 24 saat tutma, sonraki gün yeniden karar.
- **Aday iyileştirme (paper'da doğrulanacak):** limit emirle uygulama + hacim patlaması boyutu (son 365 günün hacim yüzdeliği alt üçte birde ×0.5,
  üst üçte birde ×1.5).

## 2. Tarihsel risk profili
| | Resmî (piyasa emri, sabit boyut) | Aday (limit emir + hacim boyutu) |
|---|---|---|
| Yıllık getiri (doğal boyut) | %52.6 | %77.2 |
| Yıllık oynaklık | %33.7 | %40.7 |
| Sharpe | 1.42 | 1.60 |
| En büyük düşüş | **−25.3%** | **−24.5%** |
| En kötü gün / hafta / ay | −7.2% / −10.8% / −9.9% | −10.1% / −10.7% / −13.7% |
| Günlük VaR %99 / beklenen kayıp %99 | 3.9% / 5.2% | 4.7% / 6.5% |
| Kârlı ay oranı | %61 | %59 |
| Arka arkaya en uzun zararlı ay | 3 | 2 |
| Ortalama / en yüksek brüt maruziyet | 0.51× / 1.0× | 0.53× / 1.5× |
| Net long gün / net short gün / düz gün | %49 / %42 / %5 | %51 / %41 / %5 |
| Yıllar | 2022 +63, 2023 +120, 2024 +32, 2025 +10, 2026 +36 | 2022 +100, 2023 +201, 2024 +34, 2025 +6, 2026 +66 |

**En büyük düşüş dönemleri (resmî):**
| Tepe | Dip | Toparlanma | Derinlik | Dibe kadar | Toplam süre |
|---|---|---|---|---|---|
| 2024-08-08 | 2025-04-07 | 2025-07-16 | −25.3% | 241 gün | 341 gün |
| 2022-09-21 | 2022-11-07 | 2022-11-09 | −18.0% | 46 gün | 48 gün |
| 2026-02-05 | 2026-04-06 | 2026-06-03 | −17.8% | 59 gün | 117 gün |
En kötü senaryo tipi ani çöküş değil, **kalabalığın aylarca haklı çıktığı yavaş erime** (2024 sonu – 2025 başı: kalabalık long, fiyat yükselmeye devam).
Kazanç ise tersine birkaç büyük stres gününe yoğunlaşır (son 11 ayda en iyi 5 gün çıkarılınca getiri ~0).

## 3. Önerilen risk seviyesi ve sermaye
- **Hedef oynaklık: yıllık %20** (doğal boyutun ~0.6'sı resmî, ~0.5'i aday). Bu seviyede kaldıraç gerekmez: en yüksek brüt maruziyet resmîde 0.59×,
  adayda 0.74× özsermaye. Coin başına izole marj, 1× → tasfiye mesafesi fiyatın ~%100 hareketi; pratikte tasfiye riski yok.
- %20 oynaklıkta tarihsel: resmî yıllık %30, en büyük düşüş −15%; aday yıllık %35, en büyük düşüş −12%; en kötü gün −4…−5%, en kötü ay −6…−7%.

## 4. Gelecek 12 ay beklentisi (%20 oynaklıkta, 30 günlük blok bootstrap, 5 000 senaryo)
| | Medyan getiri | %5 kötü senaryo | %95 iyi senaryo | Zarar olasılığı | Medyan en büyük düşüş | %5 kötü düşüş |
|---|---|---|---|---|---|---|
| Resmî, geçmiş olduğu gibi | +32% | −2% | +86% | %7 | −11% | −19% |
| **Resmî, kenar yarıya inerse** | **+14%** | **−15%** | +60% | **%25** | −15% | **−25%** |
| Aday, geçmiş olduğu gibi | +35% | 0% | +91% | %5 | −10% | −17% |
| **Aday, kenar yarıya inerse** | **+16%** | **−14%** | +65% | **%23** | −14% | **−24%** |
Planlamada **"kenar yarıya iner" satırı esas alınmalı**: geçmiş veri seçim yanlılığı taşıyor. Yani makul beklenti: yılda %10–20, dört yılda bir
zararlı yıl, yol boyunca −15…−25% düşüş.

## 5. Stop ve risk kuralları — kanıta dayalı
| Kural | Test sonucu | Karar |
|---|---|---|
| İşlem bazlı sabit stop (1.5×ATR, 2σ) | Getiri ve düşüşü neredeyse değiştirmiyor; son 11 ayda getiriyi düşürüyor | **Sinyal stopu yok** |
| Zamanla daralan stop | Getiriyi yarıya / sıfıra indiriyor (işlemlerin %19–58'i erken kesiliyor) | **Kullanılmaz** |
| Portföy düşüşünde boyutu yarıya indir (−15%) / −25%'te düz | %20 oynaklıkta tarihsel düşüş eşiğe zor ulaşıyor; etkisi ~0, Sharpe biraz düşüyor | Otomatik değil, **gözden geçirme tetikleyicisi** |
| Felaket stopu | — (tarihte hiç tetiklenmezdi) | **Var:** coin başına giriş fiyatından 4σ (son 30 günlük günlük oynaklık; BTC'de ~%10–12) borsa üstünde reduce-only stop-market. Amaç borsa/bağlantı kesintisinde sınırsız kaybı önlemek |
| Portföy kill-switch | Forward planı: doğal ölçekte −30% | %20 oynaklıkta **−20%'de dur ve incele**, **−25%'te kapat** (tarihsel en kötünün 1.6 katı) |
| Günlük kayıp alarmı | ES %99 ≈ −2.3…−2.6% (%20 oynaklıkta) | Bir günde −5%'ten fazla kayıp → sistem/veri hatası şüphesi, manuel kontrol (strateji kuralı değil) |

Ek test (RESULTS_trade_risk.md): işlem giriş fiyatından %3/%5/%8/%12 sert stoplar en kötü tek işlemi −5.7%'den −2.7…−4.2%'ye indiriyor ama getiriyi
%10–55 düşürüyor ve en büyük düşüşü artırıyor (−25 → −27…−33). Kullanıcının portföy merdiveni (−10% yarı, −12% çeyrek, −15% düz) doğal ölçekte
en büyük düşüşü −33%'e çıkarıyor, son 11 ay +52% → +3%. İkisi de kabul edilmedi.
**Kayıp sınırı = hedef oynaklık seçimi:** en büyük düşüş ≈ −25% × (hedef oynaklık / %34). "−20%'ye hiç yaklaşmasın" için %12–15 hedef
(tarihsel en kötü ≈ −9…−11%), kill-switch −15%.

Neden sinyal stopu yok: strateji kalabalığa karşı pozisyon alıyor; çöküşten önce çoğu zaman bir sıkışma ya da yatay dönem oluyor. Stop tam
kazancın geleceği günden önce pozisyonu kapatıyor. Risk, stopla değil **pozisyon büyüklüğüyle** yönetilir.

## 6. Uygulama
- 00:00 UTC kararından sonra: en iyi fiyat kademesine post-only limit; 60 dk içinde dolmazsa kalan miktar IOC limit (karar fiyatından en çok
  ±10 bps) ile; o da dolmazsa o günün pozisyonu eksik kalır (sonraki gün düzelir). Test: limit uygulama yılda ~+7 puan.
- Ağırlık değişmiyorsa işlem yok (devir yılda ~68× özsermaye; maliyetin ana kalemi bu).
- API anahtarı: yalnız işlem izni, para çekme kapalı, IP kısıtlı; sunucuda `.env`, repoya asla.
- Her gün mutabakat: borsadaki pozisyon = hedef ağırlık; fark varsa Telegram uyarısı.

## 7. Operasyonel riskler
| Risk | Etki | Önlem |
|---|---|---|
| Binance L/S oranı gecikir / yayınlanmaz | Karar yok | Kaydedici 01:00'a kadar dener, sonra uyarı; pozisyon bir önceki günle kalır |
| Borsa / bağlantı kesintisi | Pozisyon kontrolsüz | Felaket stopu borsada duruyor |
| Funding ani sıçraması | Taşıma maliyeti | Tarihsel etkisi yılda ~0; aşırı funding'de (|8s funding| > %0.1) uyarı |
| Sinyalin kalabalıklaşması (başkaları da kullanırsa) | Kenar erir | Forward Sharpe izlenir; 12. ay değerlendirmesi |
| Kalabalığın aylarca haklı çıktığı rejim | −15…−25% düşüş, ~1 yıl toparlanma | Boyut %20 oynaklık; kill-switch |

## 8. Yol haritası
1. **Şimdi:** sunucuda paper kayıt (resmî kural) çalışıyor. Ekle: aday (limit + hacim boyutu) ve gerçekçi dolum kaydı (00:00–01:00 5m mumları).
2. **4–8 hafta paper:** paper ile backtest aynı günlerde aynı kararı veriyor mu (parite), dolum oranı ve kayma gerçekte ne?
3. **Küçük canlı:** paritesi temizse, toplam sermayenin küçük bir kısmıyla (%20 oynaklık hedefi, felaket stopu, kill-switch açık) gerçek emir.
   Bu adım `config/pipeline_freeze.json` kararının ve canlı izninin kullanıcı tarafından açıkça verilmesini gerektirir.
4. **Ölçekleme:** forward ilk 6 ayda Sharpe > 0.5 ve düşüş planlanan aralıkta ise kademeli artırma; 12. ayda ön kayıtlı değerlendirme
   (toplam > 0, Sharpe ≥ 0.5, düşüş > −30% doğal ölçek).
5. **Durdurma:** kill-switch tetiklenirse veya 12. ay ölçütü tutmazsa canlı kapatılır, kural değiştirilmeden yeniden incelenir.

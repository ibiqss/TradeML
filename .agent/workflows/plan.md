---
description: Yeni feature veya büyük değişiklik öncesi detaylı planlama. Gereksinimler, riskler ve adım adım uygulama planı oluştur. Kod yazmadan ÖNCE kullanıcı onayını BEKLEyin.
---

# /plan — Feature Planlama Workflow

Kod yazmadan önce kapsamlı bir uygulama planı oluşturmak için kullanılır.

## Ne Zaman Kullanılır
- Yeni exit parametresi veya sinyal eklerken
- Live bot mimarisinde değişiklik yaparken
- Birden fazla dosya etkilenecekse (`models.py` + `indicator_combo.py` + `entry_engine` + `exit_engine`)
- Büyük refactoring veya yeni pipeline aşaması eklerken

---

## Adım 1: Gereksinim Analizi
- İsteği net olarak yeniden ifade et
- Başarı kriterlerini listele
- **Bu projeye özel**: Backtest-live parity etkisi var mı?
  - Yeni parametre → `models.py` + `indicator_combo.py` + `entry_engine.py` + `exit_engine.py` zinciri
  - Birim değişikliği → JSON (%) ile kod (decimal) birbirinden farklı mı?

---

## Adım 2: Etkilenen Dosyaları Belirle

Live bot değişikliklerinde standart kontrol listesi:
- [ ] `live_trading/core/models.py` → Position alanı eklendi mi?
- [ ] `live_trading/strategies/indicator_combo.py` → metadata'ya eklendi mi?
- [ ] `live_trading/core/entry_engine.py` → Position'a yazıldı mı?
- [ ] `live_trading/core/exit_engine.py` → önce pos.combo_* okunuyor mu?
- [ ] `live_trading/core/config.py` → PARAM_MAP güncellendi mi?
- [ ] `tests/` → yeni test yazılacak mı?

---

## Adım 3: Uygulama Planı

```markdown
# Uygulama Planı: [Feature Adı]

## Gereksinimler
- [Gereksinim 1]

## Değişen Dosyalar
1. **models.py** — Position'a X alanı eklenir
2. **indicator_combo.py** — analyze() metadata'ya X eklenir
3. **entry_engine.py** — _execute_entry'de Position._replace() güncellenir
4. **exit_engine.py** — _check_X() fonksiyonu combo değeri önce okur
5. **config.py** — PARAM_MAP'e X eklenir

## Riskler
- Risk: [açıklama]
  - Azaltma: [nasıl çözülür]

## Test Planı
- [ ] pytest tests/ hepsi geçmeli

## Backtest Parity Notu
- JSON birimi: % mi decimal mi?
- indicator_combo.py /100 dönüşümü yapıyor mu?
```

---

## Adım 4: Kullanıcı Onayı BEKLEyin
- Planı sun ve "Devam edeyim mi?" diye sor
- **KRİTİK**: Onay gelmeden KESİNLİKLE kod yazma
- Değişiklik isterlerse planı güncelle

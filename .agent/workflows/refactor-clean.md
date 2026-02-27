---
description: Dead code tespiti ve güvenli temizlik. Kullanılmayan import, fonksiyon, değişken ve dosyaları bul, testlerle doğrulayarak sil.
---

# /refactor-clean — Dead Code Temizlik Workflow

Kullanılmayan kodu güvenli şekilde tespit eder ve temizler.

## Ne Zaman Kullanılır
- Modül kaldırıldıktan sonra referansları temizlemek
- Büyük refactoring sonrası bakım
- `ruff` veya lint hataları temizlemek

---

## Adım 1: Dead Code Analizi

```powershell
# Kullanılmayan import'lar
python -m ruff check --select F401 live_trading/

# Kullanılmayan değişkenler
python -m ruff check --select F841 live_trading/

# Belirli bir sembolün referanslarını bul
grep -r "indicator_discoverer" --include="*.py" .
grep -r "ml_rules" --include="*.py" .
grep -r "breakeven" --include="*.py" .
grep -r "early_exit" --include="*.py" .
```

**Bu projede kesinlikle dead olan semboller** (refı varsa sil):
- `ml_rules`, `ml_shadow_strategy` (modül kaldırıldı)
- `indicator_discoverer` (strategy_pipeline.py ile değiştirildi)
- `discovery_runs/checkpoints` (pipeline_runs/ kullanılıyor)
- `breakeven`, `early_exit`, `profit_protection` (trailing stop ile değiştirildi)

---

## Adım 2: Bulguları Kategorize Et

- **GÜVENLİ**: Kullanılmayan import, unused local variable, eski yorum
- **DİKKATLİ**: Public fonksiyonlar, strateji dosyaları, JSON field'ları
- **TEHLİKELİ**: `__init__.py` export'ları, config field'ları, test mock'larında kullanılanlar

---

## Adım 3: Testlerle Doğrula — Her Silme İşlemi İçin

```powershell
# Silmeden önce
python -m pytest tests/ -q --tb=short

# Sil
# ... silme işlemi ...

# Sildikten sonra — mutlaka çalıştır
python -m pytest tests/ -q --tb=short
```

❌ Test fail → silmeyi geri al (`git checkout` veya undo).

---

## Adım 4: Özet

```
🗑️ Silinen: X öğe
  - unused import: X
  - dead function: X
  - stale comment/reference: X
⚠️ Manuel inceleme: Y öğe (DİKKATLİ kategorisi)
✅ pytest: 130 passed, 0 failed
```

## Kritik Kurallar
- **Asla** test çalıştırmadan silme
- **DİKKATLİ** kategorisi → kullanıcı onayı al
- **TEHLİKELİ** kategorisine dokunma
- `Position` dataclass'tan alan kaldırmak → tüm `_replace()` çağrılarını kontrol et
- `BotConfig`'ten alan kaldırmak → `PARAM_MAP` ve tüm `self.config.X` referanslarını kontrol et

---
description: Test-Driven Development döngüsü. Önce test yaz (RED), minimal implementasyon yap (GREEN), refactor et (IMPROVE). %80+ coverage hedefle.
---

# /tdd — Test-Driven Development Workflow

TDD döngüsünü takip ederek güvenli ve test edilmiş kod üretir.

```
RED → GREEN → REFACTOR → REPEAT
```

## Ne Zaman Kullanılır
- Yeni exit parametresi eklerken
- `Position` dataclass'a alan eklerken
- `ExitEngine`, `EntryEngine`, `RiskEngine` değişikliklerinde
- Bug düzeltirken (önce bug'ı tekrarlayan test yaz)

---

## Adım 1: Test Yaz (RED)

```powershell
# Test çalıştır — BAŞARISIZ olmasını bekliyoruz
python -m pytest tests/test_live_core.py::TestExitConditions -v --tb=short
```

Test yapısı:
```python
# tests/test_live_core.py veya test_integration.py
import pytest
from unittest.mock import MagicMock, AsyncMock
from live_trading.core.models import Position
from live_trading.core.exit_engine import ExitEngine

@pytest.mark.asyncio
async def test_partial_close_uses_combo_param():
    """combo_partial_close_pct, config default yerine kullanılmalı."""
    pos = Position(
        ...
        combo_partial_close_pct=0.03,   # %3 combo override
        combo_partial_size=0.5,
    )
    # config'de partial_close_pct=0.022 (eski default)
    # combo değeri 0.03 → bu tetiklenmeli
    result = await engine._check_partial_close(pos, curr_price=100.0, pnl_pct=0.031)
    assert result is True
```

---

## Adım 2: Minimal İmplementasyon (GREEN)

Sadece testi geçirecek kodu yaz. Fazla kod yazma.

```powershell
# Testi tekrar çalıştır — BAŞARILI olmasını bekliyoruz
python -m pytest tests/test_live_core.py::TestExitConditions -v --tb=short
```

---

## Adım 3: Refactor (IMPROVE)

Kodu iyileştir, testlerin hâlâ geçtiğini doğrula:

```powershell
# Tüm suite çalıştır
python -m pytest tests/ -q --tb=short
# 130 passed bekleniyor
```

---

## Adım 4: Coverage

```powershell
python -m pytest tests/ --cov=live_trading --cov-report=term-missing -q
```

Hedef: **%80 minimum**, exit/entry logic için **%100**.

---

## Proje Test Dosyaları

| Dosya | Kapsam |
|-------|--------|
| `tests/test_live_core.py` | DataFetcher, Telegram, temel bot modülleri |
| `tests/test_integration.py` | ExitEngine, EntryEngine, tam trade döngüsü |
| `tests/test_risk_and_config.py` | RiskEngine, state persistence, BotConfig |
| `tests/test_backtest_realism.py` | OptimizedBacktest, slippage, commission |
| `tests/test_strategy_pipeline.py` | ml/strategy_pipeline.py |
| `tests/test_websocket.py` | DataFetcher WebSocket |

---

## Önemli Kurallar
- Önce test yaz, sonra implementasyon
- `Position` mock'larında yeni `combo_*` alanlarını `None` olarak başlat
- API çağrılarını `MagicMock` / `AsyncMock` ile mock'la — gerçek exchange'e bağlanma
- Her değişiklikten sonra full suite çalıştır

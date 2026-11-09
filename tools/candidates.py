"""Candidate registry for tools/research_eval.py. Add a Candidate with its committed plan; do not edit a candidate after its results are seen (add a new name)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import big_move_crowd as m  # noqa: E402
import big_move_study as b  # noqa: E402
import regime_cell_rules as rc_  # noqa: E402
import regime_direction_rules as rd  # noqa: E402
from research_eval import Candidate  # noqa: E402

P1 = "analysis/reports/big_move_20261109/PLAN_big_move.md@6c01ec89"
P2 = "analysis/reports/big_move_20261109/PLAN_big_move_crowd.md@034c3979"
P3 = "analysis/reports/regime_direction_20261109/PLAN_regime_direction.md"
P4 = "analysis/reports/regime_cell_20261109/PLAN_regime_cell.md"
COIL = "coil_release"


def side_when(feature, level, side):
    """Fixed side while a trailing percentile condition holds (the post-hoc screen candidates)."""
    def signal(d):
        on = (d[f"P_{feature}"] <= b.LOW) if level == "low" else (d[f"P_{feature}"] >= b.HIGH)
        return pd.Series(np.where(on, side, 0.0), index=d.index)
    return signal


def _posthoc(family, plan, items):
    return [Candidate(f"{f}_{lv}", side_when(f, lv, s), f"Tarama koşulu: {f} {lv}, yön {s:+.0f}.", "momentum_or_market", family, plan, posthoc=True, params=(f, lv, s)) for f, lv, s in items]


FAMILIES = {
    "big_move_v1": [
        Candidate("COIL_BREAK", b.coil_break, "Oynaklık sıkışınca birikmiş emirler kırılımla boşalır.", COIL, "big_move_v1", P1),
        Candidate("LEVER_COIL", b.lever_coil, "Fiyat yerindeyken kaldıraç birikir, pahalı taraf tasfiye olur.", "leverage_unwind", "big_move_v1", P1),
        Candidate("RANGE_PRESS", b.range_press, "Dar oynaklıkta aralık kenarına yaslanan fiyat kenarı kırar.", COIL, "big_move_v1", P1),
        Candidate("IMPULSE", b.impulse, "Hacimli şok, bilgi yavaş yayıldığı için devam eder.", "impulse_continuation", "big_move_v1", P1),
    ],
    "big_move_posthoc_v1": _posthoc("big_move_posthoc_v1", P1, [("pos30", "low", -1.0), ("pos30", "high", 1.0), ("r72z", "high", 1.0)]),
    "big_move_crowd_v1": [
        Candidate("BREAK_AGAINST", m.break_against, "Kalabalığın ters tarafına kırılım tasfiyeyle beslenir.", COIL, "big_move_crowd_v1", P2),
        Candidate("IDLE_BREAK", m.idle_break, "Kalabalık taraf seçmemişken gelen kırılım yeni bilgi içerir.", "trend_breakout", "big_move_crowd_v1", P2),
        Candidate("TOP_VS_RETAIL", m.top_vs_retail, "Büyük hesaplar küçük hesaplardan ayrışınca büyük hesap haklıdır.", "smart_money_divergence", "big_move_crowd_v1", P2),
        Candidate("CROWD_COIL", m.crowd_coil, "Sakin piyasada yığılmış taraf oynaklık gelince sıkışır.", COIL, "big_move_crowd_v1", P2),
    ],
    "big_move_crowd_posthoc_v1": _posthoc("big_move_crowd_posthoc_v1", P2, [("crowd", "low", 1.0), ("crowd", "high", -1.0), ("dz72", "high", -1.0)]),
    "regime_cell_v1": [
        Candidate("CELL_UP_HV", rc_.cell_up_hv, "Hacimli boğa hareketine yeni para akar.", "bull_flow_continuation", "regime_cell_v1", P4),
        Candidate("CELL_UP_LV", rc_.cell_up_lv, "Sakin yükselişte agresif alım birikimdir.", "quiet_accumulation", "regime_cell_v1", P4),
        Candidate("CELL_DN_HV", rc_.cell_dn_hv, "Zorunlu satış sürerken tepkiler satılır.", "forced_selling", "regime_cell_v1", P4),
        Candidate("CELL_DN_LV", rc_.cell_dn_lv, "Yavaş düşüşte OI artıp funding pozitifse long'lar sıkışır.", "trapped_longs", "regime_cell_v1", P4),
        Candidate("CELL_RG_LV", rc_.cell_rg_lv, "Sakin yatayda fiyat aralık kenarından döner.", "range_mean_reversion", "regime_cell_v1", P4),
        Candidate("CELL_RG_HV", rc_.cell_rg_hv, "Trendsiz oynaklıkta aşırı hareket geri alınır.", "overshoot_reversal", "regime_cell_v1", P4),
    ],
    "regime_direction_v1": [
        Candidate("TREND_BOTH", rd.trend_both, "Trend kalıcılığı, iki yönde.", "time_series_momentum", "regime_direction_v1", P3),
        Candidate("TREND_SHORT", rd.trend_short, "Düşüş trendinde satış baskısı sürer.", "time_series_momentum", "regime_direction_v1", P3),
        Candidate("RANGE_FADE", rd.range_fade, "Trend yokken fiyat aralığın kenarından döner.", "range_mean_reversion", "regime_direction_v1", P3),
        Candidate("REGIME_FLIP", rd.regime_flip, "Yeni rejimin ilk günlerinde yeniden konumlanma akışı.", "regime_transition", "regime_direction_v1", P3),
    ],
}

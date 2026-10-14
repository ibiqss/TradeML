"""Global append-only trial registry, contaminated-window list and per-campaign false-discovery budget (2026-10-14).

Research tooling only; no shadow/live effect. Every evaluated candidate/parameter point is appended as one JSON line
(never rewritten), so the effective number of trials and the cross-trial Sharpe variance needed by
research_statistics.deflated_sharpe can be computed from the record instead of being guessed.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "analysis/strategy_factory/trial_registry/trials.jsonl"
REQUIRED = ("campaign", "family", "trial_id", "params", "window_start", "window_end", "stage", "metric", "value")

# Every window below has been inspected by at least one 2026-10 study; results on them are diagnostics, never fresh OOS.
CONTAMINATED_WINDOWS = (
    dict(start="2022-01-01", end="2025-11-01", reason="selection window of the 2026-10 crowd/agent campaigns"),
    dict(start="2024-07-01", end="2026-10-11", reason="test window of K2/C4, indicator_sweep and intraday_atlas (2026-10-12)"),
    dict(start="2025-11-01", end="2026-10-11", reason="'last 11 months' test window reported by >= 20 studies on 2026-10-13/14"),
)


def is_contaminated(start, end, windows=CONTAMINATED_WINDOWS):
    """True when [start, end) overlaps any inspected window (ISO dates compare lexicographically)."""
    return any(start < w["end"] and end > w["start"] for w in windows)


@dataclass(frozen=True)
class CampaignBudget:
    campaign: str
    validation_slots: int = 5            # discovered candidates promoted to validation
    validation_fdr_q: float = 0.10       # BH over validated candidates
    confirmation_slots: int = 2          # candidates allowed into forward confirmation
    confirmation_family_alpha: float = 0.05

    def confirmation_alpha_per_candidate(self):
        return self.confirmation_family_alpha / max(1, self.confirmation_slots)


REGISTRY_ENV = "TRADEBOTU_TRIAL_REGISTRY"


class TrialRegistry:
    def __init__(self, path=None):
        import os
        self.path = Path(path or os.environ.get(REGISTRY_ENV) or DEFAULT_PATH)

    def append(self, record):
        missing = [k for k in REQUIRED if k not in record]
        if missing:
            raise ValueError(f"trial record missing {missing}")
        rec = dict(record)
        rec["contaminated_window"] = is_contaminated(str(rec["window_start"]), str(rec["window_end"]))
        body = json.dumps(rec, sort_keys=True, default=str)
        rec["sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return rec

    def load(self):
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sha = rec.pop("sha256", None)
            if sha != hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode("utf-8")).hexdigest():
                raise ValueError("trial registry line was modified")
            rec["sha256"] = sha
            rows.append(rec)
        return rows

    def count(self, campaign=None, family=None):
        return sum((campaign is None or r["campaign"] == campaign) and (family is None or r["family"] == family) for r in self.load())

    def deflation_inputs(self, campaign=None, metric="sharpe_daily_unannualized", within_family_correlation=0.5):
        """Effective trials ~ families + (trials - families) * (1 - rho) and the cross-trial variance of `metric`
        (unannualized daily Sharpe, the clock research_statistics.deflated_sharpe expects)."""
        rows = [r for r in self.load() if (campaign is None or r["campaign"] == campaign) and r["metric"] == metric]
        if len(rows) < 2:
            return dict(effective_trials=None, trial_sharpe_variance=None, trials=len(rows))
        fams = len({r["family"] for r in rows})
        vals = [float(r["value"]) for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        eff = fams + (len(rows) - fams) * (1 - within_family_correlation)
        return dict(effective_trials=max(1.0, eff), trial_sharpe_variance=var, trials=len(rows), families=fams)


def budget_record(budget):
    return asdict(budget)


ALPHA_LEDGER_ENV = "TRADEBOTU_ALPHA_LEDGER"
DEFAULT_ALPHA_LEDGER = ROOT / "analysis/strategy_factory/trial_registry/alpha_ledger.jsonl"


class AlphaLedger:
    """Global confirmation error budget that new campaigns cannot reset.

    Campaign k (in order of first reservation) may spend at most total * 6 / (pi^2 k^2); the series sums to `total`,
    so the family-wise false-confirmation probability across ALL campaigns ever run stays <= total (Bonferroni over
    campaigns). Spends are append-only lines; overspending raises."""

    def __init__(self, path=None, total=0.05):
        import os
        self.path = Path(path or os.environ.get(ALPHA_LEDGER_ENV) or DEFAULT_ALPHA_LEDGER)
        self.total = float(total)

    def _rows(self):
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def campaign_index(self, campaign):
        order = []
        for r in self._rows():
            if r["campaign"] not in order:
                order.append(r["campaign"])
        return order.index(campaign) + 1 if campaign in order else len(order) + 1

    def allocation(self, campaign):
        k = self.campaign_index(campaign)
        return self.total * 6 / (math.pi ** 2 * k * k)

    def spent(self, campaign):
        return sum(r["alpha"] for r in self._rows() if r["campaign"] == campaign)

    def remaining(self, campaign):
        return self.allocation(campaign) - self.spent(campaign)

    def spend(self, campaign, candidate, alpha, note=""):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if alpha > self.remaining(campaign) + 1e-15:
            raise ValueError(f"alpha {alpha} exceeds remaining budget {self.remaining(campaign):.6f} of campaign {campaign}")
        rec = dict(campaign=campaign, candidate=candidate, alpha=float(alpha), note=note)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

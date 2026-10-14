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
    """Confirmation error budget that new campaigns cannot reset (FWER, not FDR).

    Default policy "per_period" (decided 2026-10-14): one pool of `total` (0.05) per UTC calendar year shared by every
    campaign; the probability of ANY false confirmation within a calendar year stays <= total (Bonferroni over that
    year's spends). There is NO family-wise guarantee across years. The pool renews only when the calendar year
    changes; writing into an earlier year than the ledger's latest is refused. The k^-2 / k^-1.5 policies give a
    global guarantee across all campaigns instead. Only pre-registered confirmation tests spend: every spend needs a
    preregistration id. Re-running the same (campaign, candidate, preregistration, look) is idempotent - it returns the
    original spend instead of consuming more. Reads/checks/appends happen under an exclusive lock file, so concurrent
    writers cannot overspend; lines are append-only."""

    LOCK_TIMEOUT_S = 30.0
    STALE_LOCK_S = 120.0

    POLICIES = ("k^-2", "k^-1.5", "per_period")

    def __init__(self, path=None, total=0.05, policy="per_period", clock=None):
        """policy (pre-registered, fixed for the ledger's lifetime; every row records it):
        - "per_period" (default): one pool of `total` per UTC calendar year -> FWER <= total within a year only
        - "k^-2": campaign k gets total*6/(pi^2 k^2)  -> global FWER <= total over all campaigns ever run
        - "k^-1.5": total/(zeta(1.5) k^1.5)           -> global FWER <= total, decays more slowly
        clock: callable returning an aware datetime (tests only); defaults to the UTC wall clock."""
        import os
        if policy not in self.POLICIES:
            raise ValueError(f"unknown alpha policy {policy}")
        self.path = Path(path or os.environ.get(ALPHA_LEDGER_ENV) or DEFAULT_ALPHA_LEDGER)
        self.total = float(total)
        self.policy = policy
        self._clock = clock

    # ---- locking
    def _lock(self):
        import os
        import time
        lock = self.path.with_suffix(self.path.suffix + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        while True:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return lock
            except (FileExistsError, PermissionError):  # Windows reports a lock file being deleted as PermissionError
                try:
                    if time.time() - lock.stat().st_mtime > self.STALE_LOCK_S:
                        lock.unlink()
                        continue
                except (FileNotFoundError, PermissionError):
                    pass
                if time.monotonic() - t0 > self.LOCK_TIMEOUT_S:
                    raise TimeoutError(f"alpha ledger lock busy: {lock}")
                time.sleep(0.01)

    @staticmethod
    def _unlock(lock):
        import time
        for _ in range(200):
            try:
                lock.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                time.sleep(0.005)

    def _rows(self):
        if not self.path.exists():
            return []
        rows = [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            if (r.get("policy", "k^-2"), r.get("total", 0.05)) != (self.policy, self.total):
                raise ValueError(f"alpha ledger was created with policy {r.get('policy')} total {r.get('total')}; "
                                 f"refusing to read it as {self.policy} total {self.total}")
        return rows

    # ---- budget arithmetic (pure functions of the rows)
    @staticmethod
    def _order(rows):
        order = []
        for r in rows:
            if r["campaign"] not in order:
                order.append(r["campaign"])
        return order

    def period(self):
        import datetime as dt
        now = self._clock() if self._clock else dt.datetime.now(dt.timezone.utc)
        return int(now.astimezone(dt.timezone.utc).year)

    def _check_period(self, rows):
        latest = max((r.get("period", 0) for r in rows), default=0)
        if self.period() < latest:
            raise ValueError(f"clock period {self.period()} is earlier than the ledger's latest period {latest}; refusing to write")

    def _allocation(self, rows, campaign):
        if self.policy == "per_period":
            return self.total
        order = self._order(rows)
        k = order.index(campaign) + 1 if campaign in order else len(order) + 1
        if self.policy == "k^-2":
            return self.total * 6 / (math.pi ** 2 * k * k)
        return self.total / (2.612375348685488 * k ** 1.5)

    def _remaining(self, rows, campaign):
        if self.policy == "per_period":
            year = self.period()
            return self.total - sum(r["alpha"] for r in rows if r.get("period") == year)
        return self._allocation(rows, campaign) - sum(r["alpha"] for r in rows if r["campaign"] == campaign)

    def campaign_index(self, campaign):
        order = self._order(self._rows())
        return order.index(campaign) + 1 if campaign in order else len(order) + 1

    def allocation(self, campaign):
        return self._allocation(self._rows(), campaign)

    def spent(self, campaign):
        return sum(r["alpha"] for r in self._rows() if r["campaign"] == campaign)

    def remaining(self, campaign):
        return self._remaining(self._rows(), campaign)

    def total_spent(self):
        return sum(r["alpha"] for r in self._rows())

    # ---- writes
    def _append(self, rec):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + chr(10))
            fh.flush()

    def existing(self, campaign, candidate, preregistration_id, look=1):
        for r in self._rows():
            if (r["campaign"], r["candidate"], r.get("preregistration_id"), r.get("look")) == (campaign, candidate, preregistration_id, look):
                return r
        return None

    def register_campaign(self, campaign, preregistration_id):
        """Fix the campaign's position (and therefore its allocation) before any test is run."""
        if not preregistration_id:
            raise ValueError("a preregistration id is required")
        lock = self._lock()
        try:
            rows = self._rows()
            self._check_period(rows)
            if campaign not in self._order(rows):
                self._append(dict(campaign=campaign, candidate=None, alpha=0.0, preregistration_id=preregistration_id, look=0, note="register",
                                  policy=self.policy, total=self.total, period=self.period()))
            return self._allocation(self._rows(), campaign)
        finally:
            self._unlock(lock)

    def spend(self, campaign, candidate, alpha, preregistration_id=None, look=1, note=""):
        if not preregistration_id:
            raise ValueError("only pre-registered confirmation tests may spend alpha: preregistration_id required")
        if not candidate:
            raise ValueError("candidate required")
        if not alpha > 0:
            raise ValueError("alpha must be positive")
        lock = self._lock()
        try:
            rows = self._rows()
            for r in rows:
                if (r["campaign"], r["candidate"], r.get("preregistration_id"), r.get("look")) == (campaign, candidate, preregistration_id, look):
                    return dict(r, duplicate=True)
            self._check_period(rows)
            remaining = self._remaining(rows, campaign)
            if alpha > remaining + 1e-15:
                raise ValueError(f"alpha {alpha} exceeds remaining budget {remaining:.6f} of campaign {campaign}")
            rec = dict(campaign=campaign, candidate=candidate, alpha=float(alpha), preregistration_id=preregistration_id, look=look, note=note,
                       policy=self.policy, total=self.total, period=self.period())
            self._append(rec)
            return rec
        finally:
            self._unlock(lock)

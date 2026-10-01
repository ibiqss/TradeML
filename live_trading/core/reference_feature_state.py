"""Bounded frozen feature continuation; persisted by the runtime transaction.

No model refits, no new indicator definition. Prior feature rows, EMA and
regime debounce carry their historical seed across the 512-bar boundary.
"""
from copy import deepcopy
import io
import json
import hashlib
import numpy as np
import pandas as pd
from analysis.strategy_factory.regime_contract import DEFAULT_REGIME_CONFIG, build_regime_table, advance_regime_state
from .reference_features import build_closed_features, SYMBOLS


def pack(frame):
    """Encode a bounded frame using pandas' C-backed JSON writer.

    The apparent extra ``json.loads`` is intentional: on the deployment
    host it is materially faster than pandas' Python-level ``to_dict`` split
    conversion while preserving the established checkpoint schema exactly.
    """
    return json.loads(frame.to_json(orient="split",date_format="iso",double_precision=15))


def unpack(value):
    frame=pd.read_json(io.StringIO(json.dumps(value)),orient="split")
    frame.index=pd.to_datetime(frame.index,utc=True)
    for column in frame:
        if column.endswith("_available_at"):
            frame[column]=pd.to_datetime(frame[column],utc=True)
    return frame


def _append_packed(previous, row):
    """Append one already-serialized row to a bounded split payload.

    The checkpoint contract stores 512 rows in ``orient=split`` form.  At a
    live close only one row is new; re-encoding all 512 rows was pure work and
    dominated the slow host's hourly path.  Keep the exact payload shape and
    rolling bound while copying only the small list envelopes.
    """
    if not isinstance(previous,dict) or not isinstance(row,dict):
        raise ValueError("packed frame payload required")
    previous_columns=list(previous.get("columns",()))
    row_columns=list(row.get("columns",()))
    if len(row.get("data",()))!=1:
        raise ValueError("packed frame schema mismatch")
    if previous_columns!=row_columns:
        # A prior release may have emitted the same feature set in another
        # order.  Preserve the durable order and remap the one incoming row;
        # only a genuinely different column set requires a full repack.
        if set(previous_columns)!=set(row_columns):
            raise ValueError("packed frame schema mismatch")
        positions={name:index for index,name in enumerate(row_columns)}
        row_data=[[row["data"][0][positions[name]] for name in previous_columns]]
    else:
        row_data=list(row["data"])
    limit=512
    return dict(
        columns=previous_columns,
        index=(list(previous.get("index",()))+list(row.get("index",()))) [-limit:],
        data=(list(previous.get("data",()))+row_data) [-limit:],
    )


def _roll_or_repack(previous, row, full_frame):
    """Roll a compatible payload, or migrate one legacy column layout.

    Older persisted checkpoints can legitimately carry a feature-column
    ordering from a prior frozen runtime.  A deployment must not fail its
    first close merely because the new row has the current ordering.  Repack
    that one boundary atomically; subsequent rows use the fast rolling path.
    """
    try:
        return _append_packed(previous,row)
    except ValueError as error:
        if "packed frame schema mismatch" not in str(error):
            raise
        return pack(full_frame)


def _raw_regime_from_feature_row(row):
    """Return the canonical raw regime for one already-computed row.

    ``build_closed_features`` has already produced the canonical regime
    columns.  Re-running ``build_regime_table`` over the whole 256-row tail
    here duplicated the most expensive part of the hourly continuation.  The
    scalar predicate below mirrors ``regime_contract.build_regime_table``
    exactly and is intentionally kept next to that contract's thresholds.
    """
    cfg=DEFAULT_REGIME_CONFIG
    try:
        efficiency=float(row["efficiency_96"])
        atr_rank=float(row["atr_rank_240"])
        shock_ratio=float(row["shock_ratio"])
    except (KeyError,TypeError,ValueError):
        return "UNKNOWN"
    if not np.isfinite((efficiency,atr_rank,shock_ratio)).all():
        return "UNKNOWN"
    if efficiency<=cfg.low_efficiency_max and atr_rank<=cfg.low_vol_rank_max:
        return "SIDEWAYS_LOWVOL"
    if (efficiency<=cfg.low_efficiency_max and
        atr_rank>=cfg.shock_vol_rank_min and
        shock_ratio>=cfg.shock_ratio_min):
        return "SIDEWAYS_SHOCK"
    if efficiency>=cfg.trend_efficiency_min and atr_rank>=cfg.trend_vol_rank_min:
        return "HIGH_VOL_TREND"
    return "TRANSITION"


class ReferenceFeatureState:
    def __init__(self, payload):
        if payload.get("schema_version")!="reference_feature_state_v1":
            raise ValueError("feature checkpoint schema mismatch")
        self.state=deepcopy(payload)
        if set(payload["symbols"])!=set(SYMBOLS):
            raise ValueError("feature checkpoint roster mismatch")
        # JSON is the durable interchange format, but decoding six 512-row
        # frames on every hourly close is needlessly expensive.  The worker
        # keeps these decoded frames hot and ``fork`` below shares them with a
        # staged continuation; append() only creates new frames.
        self._raw_frames=None
        self._feature_frames=None

    def _ensure_frames(self):
        if self._raw_frames is None or self._feature_frames is None:
            self._raw_frames={s:unpack(self.state["symbols"][s]["raw"]) for s in SYMBOLS}
            self._feature_frames={s:unpack(self.state["symbols"][s]["features"]) for s in SYMBOLS}

    def warm_cache(self):
        """Decode the bounded rolling frames outside the close-time path."""
        self._ensure_frames()
        return self

    def fork(self):
        """Create a cheap staged continuation without copying frame JSON.

        The packed state remains immutable until append() builds its new
        symbol payloads.  DataFrame objects are safe to share because append
        concatenates them and never mutates the cached originals.
        """
        clone=object.__new__(ReferenceFeatureState)
        clone.state=dict(self.state)
        symbols={}
        for symbol,value in self.state["symbols"].items():
            item=dict(value)
            item["ema"]=dict(value.get("ema") or {})
            item["regime"]=dict(value.get("regime") or {})
            symbols[symbol]=item
        clone.state["symbols"]=symbols
        clone._raw_frames=self._raw_frames
        clone._feature_frames=self._feature_frames
        if clone._raw_frames is None or clone._feature_frames is None:
            clone._ensure_frames()
        return clone

    def _state_for_update(self):
        updated=dict(self.state)
        symbols={}
        for symbol,value in self.state["symbols"].items():
            item=dict(value)
            item["ema"]=dict(value.get("ema") or {})
            item["regime"]=dict(value.get("regime") or {})
            symbols[symbol]=item
        updated["symbols"]=symbols
        return updated

    @classmethod
    def bootstrap(cls,sources,*,decision_at,schema_hashes):
        frames=build_closed_features(sources,decision_at=decision_at,schema_hashes=schema_hashes)
        if min(map(len,frames.values()))<512:
            raise ValueError("512 source bars required for bootstrap")
        symbols={}
        for symbol,frame in frames.items():
            regime={"current":"UNKNOWN","pending":None,"pending_count":0}
            for label in build_regime_table(frame,stable=False).raw_regime_id:
                regime=advance_regime_state(regime,label)
            symbols[symbol]=dict(raw=pack(sources[symbol].loc[frame.index].tail(512)),
                features=pack(frame.tail(512)),regime=regime,
                ema={str(span):float(frame["ema"+str(span)].iloc[-1]) for span in (24,96)})
        return cls(dict(schema_version="reference_feature_state_v1",checkpoint=pd.Timestamp(decision_at).isoformat(),
                        schema_hashes=dict(schema_hashes),symbols=symbols))

    def append(self,rows,*,decision_at,ready_at=None):
        decision=pd.Timestamp(decision_at)
        if decision!=pd.Timestamp(self.state["checkpoint"])+pd.Timedelta(hours=1):
            raise RuntimeError("INCOMPLETE_RECOVERY: feature checkpoint gap/duplicate")
        if set(rows)!=set(SYMBOLS) or any(len(frame)!=1 for frame in rows.values()):
            raise ValueError("one complete three-peer hour required")
        self._ensure_frames()
        sources={s:pd.concat([self._raw_frames[s],rows[s]]) for s in SYMBOLS}
        # ATR percentile is a 240-value rolling rank and each ATR value needs
        # a 14-bar true-range window.  Keep a small causal margin (256 bars)
        # so the latest rank is bit-for-bit identical to the full 512-row
        # computation; a 241-row tail would silently change this feature.
        feature_sources={s:sources[s].tail(256) for s in SYMBOLS}
        computed=build_closed_features(feature_sources,decision_at=decision,schema_hashes=self.state["schema_hashes"],ready_at=ready_at)
        updated=self._state_for_update()
        output={}
        for symbol,frame in computed.items():
            old=self.state["symbols"][symbol]
            last=frame.iloc[-1:].copy()
            for span in (24,96):
                alpha=2./(span+1.)
                ema=(1-alpha)*old["ema"][str(span)]+alpha*float(last.close.iloc[0])
                last["ema"+str(span)]=ema
                updated["symbols"][symbol]["ema"][str(span)]=ema
            # ``computed`` already contains the canonical regime inputs.  Do
            # not rebuild the complete regime table for this one label.
            raw_regime=_raw_regime_from_feature_row(last.iloc[0])
            regime=advance_regime_state(old["regime"],raw_regime)
            last["regime_id"]=regime["current"]
            previous=self._feature_frames[symbol]
            previous.attrs={}
            last.attrs={}
            result=pd.concat([previous,last]).tail(512)
            result.attrs=deepcopy(frame.attrs)
            output[symbol]=result
            # Encode only the new row and roll the established 512-row
            # payloads forward.  This is byte-compatible with pack() for the
            # persisted interchange structure and avoids six full-frame JSON
            # conversions on every close.
            raw_row=pack(sources[symbol].tail(1))
            feature_row=pack(last)
            updated["symbols"][symbol].update(
                raw=_roll_or_repack(old["raw"],raw_row,sources[symbol].tail(512)),
                features=_roll_or_repack(old["features"],feature_row,result),
                regime=regime)
        updated["checkpoint"]=decision.isoformat()
        self.state=updated
        self._raw_frames={s:sources[s].tail(512) for s in SYMBOLS}
        self._feature_frames=output
        return output

    @classmethod
    def bootstrap_from_price_history(cls,history,sources,*,decision_at,schema_hashes):
        """Carry the full registered price origin without transferring all data.

        Context is required for the full warm window; ancient OI is not needed
        merely to continue an EMA. The source start is recorded, never silently
        replaced by the first of 512 bars. All overlapping prices must agree.
        """
        if set(history)!=set(SYMBOLS): raise ValueError("full price roster required")
        runtime=cls.bootstrap(sources,decision_at=decision_at,schema_hashes=schema_hashes)
        lineage={}
        for symbol in SYMBOLS:
            full=history[symbol]
            warm=unpack(runtime.state["symbols"][symbol]["features"])
            if (not isinstance(full.index,pd.DatetimeIndex) or full.index.tz is None
                or not full.index.is_unique or not full.index.is_monotonic_increasing
                or full.index[-1]+pd.Timedelta(hours=1)!=pd.Timestamp(decision_at)
                or not (full.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all()):
                raise RuntimeError("FULL_PRICE_SEED_COVERAGE_INVALID")
            prices=full[["open","high","low","close"]].astype(float)
            if not np.isfinite(prices.to_numpy()).all() or (prices<=0).any().any():
                raise ValueError("invalid full price seed")
            if not warm.index.isin(full.index).all() or not np.allclose(
                prices.loc[warm.index].to_numpy(),warm[list(prices)].to_numpy(),rtol=1e-12,atol=1e-12):
                raise RuntimeError("WARMUP_PRICE_LINEAGE_MISMATCH")
            regime=build_regime_table(full,stable=True)
            for column in ("efficiency_96","atr_14","atr_rank_240","shock_ratio","regime_id"):
                warm[column]=regime.loc[warm.index,column]
            state={"current":"UNKNOWN","pending":None,"pending_count":0}
            for label in regime.raw_regime_id:
                state=advance_regime_state(state,label)
            for span in (24,96):
                ema=full.close.ewm(span=span,adjust=False,min_periods=span).mean()
                warm["ema"+str(span)]=ema.reindex(warm.index)
                runtime.state["symbols"][symbol]["ema"][str(span)]=float(ema.iloc[-1])
            runtime.state["symbols"][symbol].update(features=pack(warm),regime=state)
            lineage[symbol]=dict(start=full.index[0].isoformat(),end=full.index[-1].isoformat(),rows=len(full),
                price_sha256=hashlib.sha256(pd.util.hash_pandas_object(prices,index=True).to_numpy().tobytes()).hexdigest())
        runtime.state["price_seed_lineage"]=lineage
        return runtime

"""Bounded synchronous delivery buffer for exact-three reference candles."""
import pandas as pd
from copy import deepcopy


class ReferenceBatchBuffer:
    def __init__(self, broker):
        self.broker=broker
        self.timestamp=None
        self.items={}
        self.failed=False

    def push(self, *, symbol, candle_time, analysis_df, shadow_decision):
        if self.failed:
            raise RuntimeError("INCOMPLETE_RECOVERY: failed peer batch requires restart/reconciliation")
        stamp=pd.Timestamp(candle_time)
        if stamp.tzinfo is None:
            raise ValueError("UTC candle required")
        key=str(symbol).replace("/","").replace(":USDT","")
        if key not in {"BTCUSDT","ETHUSDT","SOLUSDT"}:
            raise ValueError("unexpected reference peer")
        if self.timestamp is not None and stamp!=self.timestamp:
            raise RuntimeError("INCOMPLETE_RECOVERY: next candle arrived before peer batch completed")
        item=dict(symbol=symbol,candle_time=stamp,analysis_df=analysis_df.copy(deep=True),shadow_decision=deepcopy(shadow_decision))
        if key in self.items:
            previous=self.items[key]
            if not analysis_df.equals(previous["analysis_df"]) or shadow_decision!=previous["shadow_decision"]:
                raise RuntimeError("same-candle peer payload changed")
            return []
        self.timestamp=stamp
        self.items[key]=item
        if len(self.items)<3:
            return []
        # On failure retain all inputs for diagnosis; caller must halt rather
        # than silently drop the failed batch and advance the checkpoint.
        try:
            events=self.broker.process_batch(list(self.items.values()))
        except BaseException:
            self.failed=True
            raise
        self.items={}
        self.timestamp=None
        return events

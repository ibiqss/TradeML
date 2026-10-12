"""Lean drop-in for the slice of Backtrader the funded economic engine uses.

The economic strategy/broker source (``economic_backtrader.py`` and
``backtrader_reference_strategy.py``) is executed a second time with ``bt``
bound to this namespace, so every strategy, broker override, sizing and
lifecycle line is the same code. Only Backtrader's generic machinery is
replaced: line buffers/feeds become plain per-bar lists and the cerebro loop
is the fixed next-mode sequence below. Orders, positions, commission and the
``BackBroker`` matching/cash code are Backtrader's own classes.

Scope (anything else raises, and the caller keeps the Backtrader engine):
one synchronized bar clock for every feed, no indicators/analyzers/observers/
timers/writers, ``runonce=False, preload=False``, cheat-on-open, default
``quicknotify``. ``run_economic_engine`` audits a sample of lean runs against
the Backtrader engine and raises on any difference.
"""
from __future__ import annotations

import datetime as _datetime
import sys
import types
from pathlib import Path

import backtrader as _bt
from backtrader.utils.dateintern import date2num as _date2num, num2date as _num2date

SESSION_END = _datetime.time(23, 59, 59, 999990)
UNSUPPORTED = "CAPABILITY_REQUIRED: lean "  # prefix: the caller falls back to Backtrader
_MAXINT = sys.maxsize


class _Line:
    """``line[ago]`` over one feed's per-bar values (Backtrader stores every line as a C double)."""
    __slots__ = ("_values", "_feed")

    def __init__(self, values, feed):
        self._values, self._feed = values, feed

    def __getitem__(self, ago):
        return self._values[self._feed._i + ago]

    def __setitem__(self, ago, value):
        self._values[self._feed._i + ago] = float(value)


class _DateTimeLine(_Line):
    __slots__ = ()

    def datetime(self, ago=0, tz=None, naive=True):
        return _num2date(self._values[self._feed._i + ago], tz=tz, naive=naive)

    def date(self, ago=0, tz=None, naive=True):
        return self.datetime(ago, tz=tz, naive=naive).date()


class _Params(types.SimpleNamespace):
    pass


def _merged(cls, attribute):
    """Backtrader-style class attribute inheritance: base first, subclasses override/extend."""
    merged = {}
    for klass in reversed(cls.__mro__):
        value = klass.__dict__.get(attribute)
        if value is None:
            continue
        items = value.items() if isinstance(value, dict) else value
        for item in items:
            if attribute == "lines":
                merged.setdefault(item, None)
            else:
                name, default = item
                merged[name] = default
    return merged


class PandasDirectData:
    """``bt.feeds.PandasDirectData`` (itertuples rows: position 0 is the index) without line buffers."""
    lines = ("datetime", "open", "high", "low", "close", "volume", "openinterest")
    params = (("datetime", 0), ("open", 1), ("high", 2), ("low", 3), ("close", 4), ("volume", 5), ("openinterest", 6))

    def __init__(self, dataname, **kwargs):
        import numpy as np
        unknown = set(kwargs) - {"name"}
        if unknown:
            raise ValueError(UNSUPPORTED + f"feed parameters {sorted(unknown)}")
        params = _merged(type(self), "params")
        names = list(_merged(type(self), "lines"))
        frame = dataname
        self._i = -1
        self._n = len(frame)
        self._name = kwargs.get("name", "")
        self._compensate = None
        self.p = _Params(dataname=frame, sessionend=SESSION_END, tz=None, **params)
        columns = list(frame.columns)
        for name in names:
            position = params[name]
            if name == "datetime":
                if position != 0:
                    raise ValueError(UNSUPPORTED + "feed datetime must be the frame index")
                values = [_date2num(stamp.to_pydatetime()) for stamp in frame.index]
                line = _DateTimeLine(values, self)
            elif position < 0:
                line = _Line([float("nan")] * self._n, self)
            else:
                line = _Line(np.asarray(frame[columns[position - 1]], dtype=float).tolist(), self)
            setattr(self, name, line)

    def __len__(self):
        return self._i + 1

    def date2num(self, dt):
        return _date2num(dt)


class _Env:
    def __init__(self, cerebro):
        self._cerebro = cerebro

    def runstop(self):
        self._cerebro._event_stop = True


class Strategy:
    """The ``bt.Strategy`` surface the economic strategy uses; params merge like Backtrader's."""
    params = ()

    def __init__(self):
        pass

    # Order API (identical to backtrader.strategy.Strategy for explicit sizes).
    def getdatabyname(self, name):
        return self.env.datasbyname[name]

    def getposition(self, data=None, broker=None):
        data = data if data is not None else self.datas[0]
        return (broker or self.broker).getposition(data)

    def cancel(self, order):
        self.broker.cancel(order)

    def buy(self, data=None, size=None, price=None, plimit=None, exectype=None, valid=None, tradeid=0, oco=None,
            trailamount=None, trailpercent=None, parent=None, transmit=True, **kwargs):
        if isinstance(data, str):
            data = self.getdatabyname(data)
        data = data if data is not None else self.datas[0]
        if size is None:
            raise ValueError(UNSUPPORTED + "strategy requires explicit order sizes")
        if size:
            return self.broker.buy(self, data, size=abs(size), price=price, plimit=plimit, exectype=exectype, valid=valid,
                                   tradeid=tradeid, oco=oco, trailamount=trailamount, trailpercent=trailpercent,
                                   parent=parent, transmit=transmit, **kwargs)
        return None

    def sell(self, data=None, size=None, price=None, plimit=None, exectype=None, valid=None, tradeid=0, oco=None,
             trailamount=None, trailpercent=None, parent=None, transmit=True, **kwargs):
        if isinstance(data, str):
            data = self.getdatabyname(data)
        data = data if data is not None else self.datas[0]
        if size is None:
            raise ValueError(UNSUPPORTED + "strategy requires explicit order sizes")
        if size:
            return self.broker.sell(self, data, size=abs(size), price=price, plimit=plimit, exectype=exectype, valid=valid,
                                    tradeid=tradeid, oco=oco, trailamount=trailamount, trailpercent=trailpercent,
                                    parent=parent, transmit=transmit, **kwargs)
        return None

    def close(self, data=None, size=None, **kwargs):
        if isinstance(data, str):
            data = self.getdatabyname(data)
        elif data is None:
            data = self.datas[0]
        possize = self.getposition(data, self.broker).size
        size = abs(size if size is not None else possize)
        if possize > 0:
            return self.sell(data=data, size=size, **kwargs)
        elif possize < 0:
            return self.buy(data=data, size=size, **kwargs)
        return None

    # Default stage hooks (Backtrader's).
    def prenext(self):
        pass

    def nextstart(self):
        self.next()

    def next(self):
        pass

    def prenext_open(self):
        pass

    def nextstart_open(self):
        self.next_open()

    def next_open(self):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def notify_order(self, order):
        pass

    def notify_trade(self, trade):
        pass


class Cerebro:
    """Fixed next-mode loop of ``Cerebro._runnext`` for synchronized feeds and one strategy."""

    def __init__(self, stdstats=False, cheat_on_open=False, **kwargs):
        if stdstats or not cheat_on_open or kwargs:
            raise ValueError(UNSUPPORTED + "cerebro supports stdstats=False, cheat_on_open=True only")
        self.datas, self.datasbyname = [], {}
        self._broker, self._strategy, self._event_stop = None, None, False

    def setbroker(self, broker):
        self._broker = broker

    @property
    def broker(self):
        return self._broker

    def adddata(self, data, name=None):
        if name is not None:
            data._name = name
        self.datas.append(data)
        self.datasbyname[data._name] = data
        return data

    def addstrategy(self, strategy, *args, **kwargs):
        if args or self._strategy is not None:
            raise ValueError(UNSUPPORTED + "cerebro runs exactly one keyword-configured strategy")
        self._strategy = (strategy, kwargs)

    def run(self, runonce=True, preload=True):
        if runonce or preload or self._strategy is None or not self.datas:
            raise ValueError(UNSUPPORTED + "cerebro runs next mode without preloading")
        lengths = {data._n for data in self.datas}
        if len(lengths) != 1:
            raise ValueError(UNSUPPORTED + "cerebro requires one synchronized bar clock")
        first = self.datas[0].datetime._values
        if any(data.datetime._values != first for data in self.datas[1:]):
            raise ValueError(UNSUPPORTED + "cerebro requires one synchronized bar clock")
        broker = self._broker
        broker.start()
        cls, kwargs = self._strategy
        defaults = _merged(cls, "params")
        unknown = set(kwargs) - set(defaults)
        if unknown:
            raise ValueError(f"unknown strategy parameters {sorted(unknown)}")
        strategy = cls.__new__(cls)
        strategy.p = strategy.params = _Params(**dict(defaults, **kwargs))
        strategy.env = strategy.cerebro = self
        strategy.broker = broker
        strategy.datas = list(self.datas)
        strategy.data = self.datas[0]
        strategy._orderspending = []
        strategy.__init__()
        strategy._minperstatus = _MAXINT
        strategy.start()
        for index in range(lengths.pop()):
            for data in self.datas:
                data._i = index
            # Strategy._next_open: the status is the one computed by the previous _next.
            status = strategy._minperstatus
            if status < 0:
                strategy.next_open()
            elif status == 0:
                strategy.nextstart_open()
            else:
                strategy.prenext_open()
            if self._event_stop:
                break
            # Cerebro._brokernotify (non-quick notifications are only queued here).
            broker.next()
            while True:
                order = broker.get_notification()
                if order is None:
                    break
                if not order.p.simulated:
                    strategy._orderspending.append(order)
            if self._event_stop:
                break
            # Strategy._next -> LineIterator._next: notify, then the stage hook, then clear().
            for order in strategy._orderspending:
                if order.exectype != order.Historical or order.histnotify:
                    strategy.notify_order(order)
            status = strategy._minperstatus = max(1 - len(data) for data in self.datas)
            if status < 0:
                strategy.next()
            elif status == 0:
                strategy.nextstart()
            else:
                strategy.prenext()
            strategy._orderspending = []
            if self._event_stop:
                break
        strategy.stop()
        broker.stop()
        return [strategy]


feeds = types.SimpleNamespace(PandasDirectData=PandasDirectData)
bt = types.SimpleNamespace(
    Cerebro=Cerebro, Strategy=Strategy, feeds=feeds, brokers=_bt.brokers, Order=_bt.Order,
    num2date=_bt.num2date, date2num=_bt.date2num, __lean__=True)


_SOURCES = {
    "analysis.strategy_factory.backtrader_reference_strategy": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "research.execution.economic_backtrader": "research/execution/economic_backtrader.py",
}
_TWINS = {}


def _twin_source(text, module):
    """The module's own source with only its Backtrader (and reference-strategy) imports rebound."""
    replacements = [("import backtrader as bt\n", "from research.execution.lean_backtrader import bt\n")]
    if module == "research.execution.economic_backtrader":
        replacements.append(("from analysis.strategy_factory.backtrader_reference_strategy import (",
                             "from research.execution._lean_backtrader_reference_strategy import ("))
    text = text.replace("\r\n", "\n")
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f"lean twin cannot rebind {module}: import line changed")
        text = text.replace(old, new)
    return text


def twin(source_bytes=None, reference_bytes=None):
    """Lean twin of ``economic_backtrader`` built from the given (default: on-disk) source bytes."""
    import hashlib
    root = Path(__file__).resolve().parents[2]
    sources = {
        "analysis.strategy_factory.backtrader_reference_strategy": reference_bytes,
        "research.execution.economic_backtrader": source_bytes,
    }
    sources = {name: value if value is not None else (root / path).read_bytes() for (name, value), path in
               zip(sources.items(), _SOURCES.values())}
    key = tuple(hashlib.sha256(value).hexdigest() for value in sources.values())
    if key in _TWINS:
        return _TWINS[key]
    modules = {}
    for name, alias in (("analysis.strategy_factory.backtrader_reference_strategy", "research.execution._lean_backtrader_reference_strategy"),
                        ("research.execution.economic_backtrader", "research.execution._lean_economic_backtrader")):
        module = types.ModuleType(alias)
        module.__file__ = str(root / _SOURCES[name])
        module.__package__ = "research.execution"
        sys.modules[alias] = module
        code = compile(_twin_source(sources[name].decode("utf-8"), name), module.__file__, "exec", dont_inherit=True)
        exec(code, module.__dict__)
        modules[name] = module
    economic = modules["research.execution.economic_backtrader"]
    economic._ENGINE_BACKEND = "lean"
    _TWINS.clear()
    _TWINS[key] = economic
    return economic

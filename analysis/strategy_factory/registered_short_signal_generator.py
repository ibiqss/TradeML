"""Compatibility import. Canonical implementation: research.strategies.short_ranker."""
import sys
from research.strategies import short_ranker as _implementation

sys.modules[__name__] = _implementation

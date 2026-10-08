"""Compatibility import. Canonical implementation: research.execution.decision_trace."""
import sys
from research.execution import decision_trace as _implementation

sys.modules[__name__] = _implementation

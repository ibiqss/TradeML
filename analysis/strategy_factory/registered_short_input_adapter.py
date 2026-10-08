"""Compatibility import. Canonical implementation: research.execution.short_inputs."""
import sys
from research.execution import short_inputs as _implementation

sys.modules[__name__] = _implementation

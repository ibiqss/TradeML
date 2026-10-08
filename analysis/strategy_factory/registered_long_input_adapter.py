"""Compatibility import. Canonical implementation: research.execution.long_inputs."""
import sys
from research.execution import long_inputs as _implementation

sys.modules[__name__] = _implementation

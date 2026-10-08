"""Compatibility import. Canonical implementation: research.execution.registered_inputs."""
import sys
from research.execution import registered_inputs as _implementation

sys.modules[__name__] = _implementation

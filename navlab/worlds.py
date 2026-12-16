"""Compatibility alias for navlab.environment.worlds."""
import sys
from .environment import worlds

sys.modules[__name__] = worlds

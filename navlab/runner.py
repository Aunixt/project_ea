"""Compatibility alias for navlab.evaluation.runner."""
import sys
from .evaluation import runner

sys.modules[__name__] = runner

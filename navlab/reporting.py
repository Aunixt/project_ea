"""Compatibility alias for navlab.evaluation.reporting."""
import sys
from .evaluation import reporting

sys.modules[__name__] = reporting

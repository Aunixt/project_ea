"""Compatibility alias for navlab.evaluation.verification."""
import sys
from .evaluation import verification

sys.modules[__name__] = verification

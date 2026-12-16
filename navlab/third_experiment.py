"""Compatibility alias for navlab.evaluation.third_experiment."""
import sys
from .evaluation import third_experiment

sys.modules[__name__] = third_experiment

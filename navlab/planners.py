"""Legacy DWA imports. New code uses navlab.methods.dwa."""
from .environment.worlds import wrap
from .methods.dwa import DWA, Parameters

__all__ = ["DWA", "Parameters", "wrap"]

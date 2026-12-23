"""
PyStateMC - Python State Monte Carlo utilities

This module provides utilities for Monte Carlo simulations and state-based analysis.
"""

try:
    import openturns  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "openturns":
        raise
    raise ModuleNotFoundError(
        'pyuqspice.pystatemc needs OpenTURNS. Install it with: pip install "pyuqspice[uq]"',
        name="openturns",
    ) from e

from . import pcarchitects

__all__ = ["pcarchitects"]

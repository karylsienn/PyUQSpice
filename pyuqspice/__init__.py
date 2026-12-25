"""
PyUQSpice - Tools for uncertainty quantification and LTSpice simulation

This package provides utilities for working with LTSpice simulations and
uncertainty quantification analysis.

`pyuqspice.ltspicer` works with the basic installation. `pyuqspice.pystatemc`
needs OpenTURNS, installed with `pip install "pyuqspice[uq]"`.
"""
import importlib

__version__ = "0.1.1"
__author__ = "Karol Niewiadomski"
__email__ = "niewiadomski.k@wp.pl"

__all__ = ["ltspicer", "pystatemc"]


def __getattr__(name):
    # Load the subpackages on first use, so that OpenTURNS stays optional.
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

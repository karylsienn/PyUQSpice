# PyUQSpice

Tools for uncertainty quantification and LTSpice.

The `ltspicer` library provides an interface to LTSpice. This means it is possible to create netlists, run LTSpice, and read the data from an LTSpice simulation. 
It also works with NGSpice, Xyce and QSPICE, see the [guide](https://github.com/karylsienn/PyUQSpice/blob/main/docs/ltspicer.md).
The library `pystatemc` is an interface for creating a Polynomial Chaos analysis, including sensitivity analysis. This library is for further development.


## Installation

```bash
# The SPICE part only (ltspicer)
pip install pyuqspice

# With the uncertainty analyses (pystatemc), which need OpenTURNS
pip install "pyuqspice[uq]"
```

For development, install a clone in editable mode and run the tests from its root:

```bash
git clone https://github.com/karylsienn/PyUQSpice
cd PyUQSpice
pip install -e ".[uq,dev]"
pytest
```

LTspice is not included. Install it separately to run simulations; reading existing `.raw` files does not need it.

## Usage Examples

### Using the complete package:
```python
import pyuqspice
from pyuqspice.ltspicer.readers import RawReader
from pyuqspice.ltspicer.runners import LTSpiceRunner
from pyuqspice.pystatemc.pcarchitects import PCArchitect

# Read LTSpice raw files
reader = RawReader("path/to/file.raw")
data = reader.get_pandas()

# Run LTSpice simulations
runner = LTSpiceRunner()
runner.run("path/to/circuit.asc")
```

### Using just ltspicer functionality:
```python
from pyuqspice.ltspicer import readers, runners, pathfinder, sweepers

# All ltspicer functionality is available
reader = readers.RawReader("path/to/file.raw")
runner = runners.LTSpiceRunner()
```

## Dependencies

PyUQSpice needs Python 3.11 or later. These are installed automatically:

- numpy
- pandas
- openturns 1.21 or later, only with the `uq` extra

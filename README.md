# PyUQSpice

[![PyPI](https://img.shields.io/pypi/v/pyuqspice)](https://pypi.org/project/pyuqspice/)
[![Tests](https://github.com/karylsienn/PyUQSpice/actions/workflows/python-package.yml/badge.svg?branch=main)](https://github.com/karylsienn/PyUQSpice/actions/workflows/python-package.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/karylsienn/PyUQSpice/blob/main/LICENSE)

Run SPICE simulations from Python, read `.raw` files fast, and find out how component tolerances affect your circuit.

PyUQSpice is written for EMC engineers, but works with any SPICE netlist. For example, 100 simulations of an EMI
filter are enough to get the spread of its insertion loss, and the component that causes it at each frequency:

![Insertion loss of an EMI filter with its 95% interval, and the influence of each component over frequency](https://raw.githubusercontent.com/karylsienn/PyUQSpice/main/docs/images/emi_filter.png)

## Why PyUQSpice

- **More than Monte Carlo.** The `mc()` function of LTspice draws random values, but does not tell you which component
  matters. PyUQSpice fits a Polynomial Chaos model to a small number of simulations, and computes the mean,
  the 95% interval and the sensitivity to each component from it. The statistics come from
  [OpenTURNS](https://openturns.github.io/www/).
- **Fast reading of `.raw` files.** Traces are views into the contents of the file, so nothing is copied or converted
  until you need it. Stepped simulations and files with several analyses are supported.
- **One interface to several simulators.** LTspice, NGSpice and Xyce, on Windows, macOS and Linux
  ([what has been tested](#simulators)).

The package has two parts, which can be used separately:

| Part | What it does |
|---|---|
| `pyuqspice.ltspicer` | runs simulators, adds parameter sweeps to netlists, reads `.raw` and `.log` files |
| `pyuqspice.pystatemc` | samples the tolerances and fits Polynomial Chaos models. It also accepts data from other sources |

## Installation

```bash
pip install "pyuqspice[uq]"   # everything
pip install pyuqspice         # only ltspicer, without OpenTURNS
```

Python 3.11 or later is needed. The simulator is not included, so install it separately. Reading existing files works without it.

## Run a simulation and read the results

```python
from pyuqspice.ltspicer.runners import get_runner

result = get_runner("ngspice").run("emi_filter.cir")   # or "ltspice", "xyce"
reader = result.read("ac")

frequency = reader.get_x()
vout = reader.get_trace("V(out)")             # NumPy array, a view into the file contents
df = reader.get_pandas(columns=["V(out)"])    # or a pandas data frame
```

If you already have a `.raw` file, open it directly:

```python
from pyuqspice.ltspicer.readers import RawReader

reader = RawReader("emi_filter.raw")
print(reader.analyses, reader.get_steps())
```

The [guide](https://github.com/karylsienn/PyUQSpice/blob/main/docs/ltspicer.md) describes the supported analyses,
the results of `.meas` and `.four`, sweeps and very large files.

## Example: tolerances of an EMI filter

The filter has a 47 µH choke and a 100 nF capacitor. Their parasitics decide what happens at high frequencies.
Every value with a tolerance is a parameter of the netlist, `emi_filter.cir`:

```spice
* EMI filter: 47 uH choke and 100 nF capacitor with their parasitics, 50 ohm source and receiver
.param Lf=47u Cw=20p Cf=100n ESL=15n
V1 src 0 AC 2
RS src in 50
L1 in out {Lf}
C1 in out {Cw}
R1 in out 5k
C2 out n1 {Cf}
L2 n1 n2 {ESL}
R2 n2 0 0.1
RL out 0 50
.ac dec 50 150k 30Meg
.end
```

Describe the tolerances, simulate 100 samples and fit the model:

```python
import shutil
import numpy as np
from pyuqspice.ltspicer.runners import NGSpiceRunner
from pyuqspice.ltspicer.sweepers import NGSpiceSweeper
from pyuqspice.pystatemc.pcarchitects import PCArchitect

def tolerance(nominal, percent):
    spread = nominal * percent / 100
    return {"distribution": "uniform", "parameters": {"min": nominal - spread, "max": nominal + spread}}

pc = PCArchitect({
    "Lf": tolerance(47e-6, 20),   # choke
    "Cw": tolerance(20e-12, 30),  # winding capacitance of the choke
    "Cf": tolerance(100e-9, 10),  # capacitor
    "ESL": tolerance(15e-9, 30),  # inductance of the capacitor
})
samples = pc.experimental_designer.get_lhs_design_pandas(100)

shutil.copy("emi_filter.cir", "emi_filter_sweep.cir")      # the sweep is written into the netlist
NGSpiceSweeper().add_sweep("emi_filter_sweep.cir", samples)
results = NGSpiceRunner().run("emi_filter_sweep.cir").read("ac").get_pandas(columns=["V(out)"])
results["IL"] = -20 * np.log10(results.pop("V(out)").abs())  # without the filter, the output is 1 V

pc.compute_pc_expansion(samples, results)
mean = pc.get_mean()                       # one row for each frequency
interval = pc.get_confidence_interval(95)  # interval["lower"], interval["upper"]
sobol = pc.get_total_sobol_indices()       # sobol["ESL"] is the influence of the ESL
```

Insertion loss in dB, and the total Sobol index of each component (its share of the variance, including interactions):

| Frequency | Mean | 95% interval | `Lf` | `Cw` | `Cf` | `ESL` |
|---|---|---|---|---|---|---|
| 150 kHz | 9.6 | 8.4 to 10.8 | 0.39 | 0.00 | 0.61 | 0.00 |
| 1 MHz | 40.1 | 37.9 to 42.2 | 0.78 | 0.00 | 0.21 | 0.01 |
| 5 MHz | 81.6 | 75.0 to 87.9 | 0.12 | 0.16 | 0.04 | 0.76 |
| 30 MHz | 34.3 | 30.4 to 38.7 | 0.00 | 0.49 | 0.00 | 0.51 |

So a choke with a tighter tolerance helps at 1 MHz, but not at 30 MHz, where only the parasitics matter.

The limits of the interval agree with a Monte Carlo analysis of 2000 simulations: the difference is at most 0.5 dB,
at the resonance, and typically below 0.1 dB. The
[complete script](https://github.com/karylsienn/PyUQSpice/blob/main/examples/emi_filter.py) also makes this comparison
and the figure.

Sharp resonances and many components can need more samples or another `max_total_degree`. `compute_pc_expansion` warns
if the fit is poor. For a better estimate of its quality, without new simulations or with some:

```python
pc.get_fit_quality()                      # Q2 of each output at each frequency, 1 is a perfect fit
pc.validate(new_samples, new_results)     # the same, from simulations that were not used for the fit
```

In this example Q2 is at least 0.96, and lowest near the resonance.

With LTspice, use `LTSpiceRunner` and `Sweeper` instead. The sweep then becomes a `.step` command.

Tolerances can be normal, truncated normal, uniform, beta or gamma distributed, or have any one-dimensional
distribution of OpenTURNS. They are independent, unless you describe the dependence with a copula, for example for
two capacitors from the same batch:

```python
import openturns as ot

correlation = ot.CorrelationMatrix(2)
correlation[0, 1] = 0.8
capacitor = {"distribution": "truncatednormal", "parameters": {"mu": 100e-9, "sd": 5e-9, "min": 90e-9, "max": 110e-9}}
pc = PCArchitect({"C1": capacitor, "C2": capacitor}, copula=ot.NormalCopula(correlation))
```

There are no Sobol indices for dependent tolerances, because their influences cannot be separated.

## Simulators

| Simulator | Tested on | Sweep |
|---|---|---|
| NGSpice | Windows, macOS, Linux (automatic checks) | `NGSpiceSweeper` |
| Xyce | Linux (automatic checks) | write `.STEP` in the netlist |
| LTspice | macOS, version 26. Starting it on Windows is **not tested yet** | `Sweeper` |
| QSPICE | **not tested yet** with the simulator | write `.step` in the netlist |

If you can try one that is not tested yet, please [tell us how it went](https://github.com/karylsienn/PyUQSpice/issues).

## Development

PyUQSpice is at an early stage, and names may still change between versions. Questions, bug reports and pull requests are welcome.

```bash
git clone https://github.com/karylsienn/PyUQSpice
cd PyUQSpice
pip install -e ".[uq,dev]"
pytest
```

## License

[MIT](https://github.com/karylsienn/PyUQSpice/blob/main/LICENSE)

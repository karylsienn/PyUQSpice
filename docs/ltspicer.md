# ltspicer: running SPICE simulators and reading their results

| Simulator | Runner | Path variable | Sweep |
|---|---|---|---|
| LTspice (Windows, macOS, Linux with wine) | `LTSpiceRunner` | `LTSPICE_PATH` | `Sweeper` |
| NGSpice | `NGSpiceRunner` | `NGSPICE_PATH` | `NGSpiceSweeper` |
| Xyce | `XyceRunner` | `XYCE_PATH` | write `.STEP` in the netlist |
| QSPICE (Windows, or wine) | `QSpiceRunner` | `QSPICE_PATH` | write `.step` in the netlist |

The automatic checks run NGSpice (Windows, macOS, Linux) and Xyce (Linux) and compare the results with
hand calculations. LTspice 26 has been tested in the same way on macOS, but not by the
automatic checks, and older LTspice files are read in the tests. Starting LTspice on Windows has not been tried yet. QSPICE support follows the
published descriptions and has not been tried with the simulator itself yet.

The same tests run LTspice and QSPICE where these are installed: `python -m pytest pyuqspice/tests/simulators_test.py`.

The executable is searched for in `PATH` and in the usual folders. Otherwise, give its path to
the runner or set the variable from the table.

```python
from pyuqspice.ltspicer.runners import get_runner

result = get_runner("ngspice").run("filter.cir")
reader = result.read("ac")           # or RawReader("filter.raw", analysis="ac")
df = reader.get_pandas(columns=["V(out)"])
vout = reader.get_trace("V(out)")    # a view into the file contents, nothing is copied
```

Names of variables ignore upper and lower case, so `V(out)` also finds the `v(out)` of NGSpice.

## Analyses

`reader.analyses` lists what is in the file and `reader.select("transient")` switches without reading it again.

| Netlist | Name | First column of `get_pandas` |
|---|---|---|
| `.tran` | `transient` | `time` |
| `.ac` | `ac` | `frequency` |
| `.dc` | `dc` | the swept source or parameter |
| `.op` | `op` | none |
| `.noise` | `noise`, `integrated noise` | `frequency`, none |
| `.tf` | `tf` | none |
| `.pz` | `pz` | none |
| `.sens` | `sens` | none (`frequency` for an AC sensitivity) |
| `.disto` | `disto2`, `disto3` | `frequency` |
| `.sp` | `sp` | `frequency` |
| `fft` of NGSpice | `fft` | `frequency` |

In raw files of Xyce, `.op` is called `dc`, and `.noise` contains the results of the `.ac` analysis and no noise.
A stepped `.ac` also stores the operating points, so choose it with `analysis="ac"`.

## Measurements and Fourier analysis

Results of `.meas` and `.four` are in the log file and not in the raw file. Those of LTspice and NGSpice can be
read, not yet those of Xyce and QSPICE:

```python
result.read_measurements().get_pandas()   # or MeasurementReader("filter.log"), one row for each step
result.read_fourier().get_pandas()        # or FourierAnalysisReader("filter.log"), one row for each harmonic
result.read_fourier().get_distortion()    # DC component and THD
```

Stepped parameters are added as columns. A failed measurement is NaN. Complex results of `.ac` are complex
numbers, also if LTspice writes them in decibels.

NGSpice skips `.meas` and `.four` when it writes a raw file. With `NGSpiceSweeper` it evaluates `.meas`, but
`.four` only if it is run without a raw file: `ngspice -b -o filter.log filter.cir`.

## Sweeps with LTspice

`Sweeper().add_sweep("filter.net", samples)` adds a `.step` command with one step for each row of a data frame.
The columns are the names of parameters. Nominal values of these parameters in the netlist become comments, because
LTspice needs one definition of each parameter. `Sweeper().clean("filter.net")` removes the sweep and brings the
nominal values back. Adding a sweep again replaces the earlier one.

## Sweeps with NGSpice

NGSpice has no `.step`. `NGSpiceSweeper` runs the netlist once for each row of a data frame, and
the results are read as steps, the same as for LTspice:

```python
from pyuqspice.ltspicer.runners import NGSpiceRunner
from pyuqspice.ltspicer.sweepers import NGSpiceSweeper

NGSpiceSweeper().add_sweep("filter.cir", samples)   # columns are the names of parameters
reader = NGSpiceRunner().run("filter.cir", timeout=None).read("ac")
reader.get_trace("V(out)", step=1)                  # result of the first row
```

## LTspice netlists in NGSpice

`NGSpiceRunner(compatibility="ltpsa")` lets NGSpice accept more of the LTspice syntax, but not all of it. NGSpice 42 still
stops at parasitics that are written on the line of a capacitor or an inductor, with `unknown parameter (rser)`.
Write them as separate elements:

```spice
* C1 a b 100n Rser=0.1 Lser=15n
C1 a c1_1 100n
RC1_s c1_1 c1_2 0.1
LC1_s c1_2 b 15n

* L1 a b 47u Rser=10m Rpar=5k Cpar=20p
L1 a l1_1 47u
RL1_s l1_1 b 10m
RL1_p a b 5k
CL1_p a b 20p
```

LTspice gives an inductor without `Rser` a series resistance of 1 mΩ, unless it is coupled to others by a `K` line, and
by default some damping if it has no `Rpar`. NGSpice does neither, so add them if they matter for your circuit.
Also remove `.step` lines and use `NGSpiceSweeper` instead.

## Large files

`RawReader(path, memmap=True)` maps the file instead of loading it, so that only the used parts are read.
Do not use it if the simulator will overwrite the file while the reader or a trace is still in use.

# ltspicer: running SPICE simulators and reading their results

| Simulator | Runner | Path variable | Sweep |
|---|---|---|---|
| LTspice (Windows, macOS, Linux with wine) | `LTSpiceRunner` | `LTSPICE_PATH` | `Sweeper` |
| NGSpice | `NGSpiceRunner` | `NGSPICE_PATH` | `NGSpiceSweeper` |
| Xyce | `XyceRunner` | `XYCE_PATH` | write `.STEP` in the netlist |
| QSPICE (Windows, or wine) | `QSpiceRunner` | `QSPICE_PATH` | write `.step` in the netlist |

LTspice files and NGSpice (version 42) have been tested. Support for Xyce follows its source code, and
QSPICE the published descriptions; neither has been tried with the simulator itself yet.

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

Results of `.meas` and `.four` are in the log file and not in the raw file. They are not read yet.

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

## Large files

`RawReader(path, memmap=True)` maps the file instead of loading it, so that only the used parts are read.
Do not use it if the simulator will overwrite the file while the reader or a trace is still in use.

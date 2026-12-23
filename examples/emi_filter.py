"""
Tolerance analysis of an EMI filter with Polynomial Chaos.

Run it in this folder. It needs NGSpice and `pip install "pyuqspice[uq]" matplotlib`.
With `--check`, the result is compared with a Monte Carlo analysis of 2000 simulations.
"""
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import openturns as ot
import pandas as pd

from pyuqspice.ltspicer.runners import NGSpiceRunner
from pyuqspice.ltspicer.sweepers import NGSpiceSweeper
from pyuqspice.pystatemc.pcarchitects import PCArchitect


def tolerance(nominal, percent):
    spread = nominal * percent / 100
    return {"distribution": "uniform", "parameters": {"min": nominal - spread, "max": nominal + spread}}


def insertion_loss(samples, netlist):
    """Simulates every row of `samples`. The sweep is added to a copy of the netlist."""
    shutil.copy("emi_filter.cir", netlist)
    NGSpiceSweeper().add_sweep(netlist, samples)
    results = NGSpiceRunner().run(netlist, timeout=None).read("ac").get_pandas(columns=["V(out)"])
    # Without the filter, the receiver gets 1 V
    results["IL"] = -20 * np.log10(results.pop("V(out)").abs())
    return results


ot.RandomGenerator.SetSeed(1)
pc = PCArchitect({
    "Lf": tolerance(47e-6, 20),   # choke
    "Cw": tolerance(20e-12, 30),  # winding capacitance of the choke
    "Cf": tolerance(100e-9, 10),  # capacitor
    "ESL": tolerance(15e-9, 30),  # inductance of the capacitor
})
samples = pc.experimental_designer.get_lhs_design_pandas(100)
results = insertion_loss(samples, "emi_filter_sweep.cir")
pc.compute_pc_expansion(samples, results)

frequency = np.sort(results["frequency"].unique())
mean = pc.get_mean()["IL"]
interval = pc.get_confidence_interval(95)
sobol = pc.get_total_sobol_indices()

summary = pd.DataFrame({"mean": mean, "lower": interval["lower"]["IL"], "upper": interval["upper"]["IL"],
                        **{name: indices["IL"] for name, indices in sobol.items()}})
summary.insert(0, "MHz", frequency / 1e6)
print(summary.iloc[[np.abs(frequency - f).argmin() for f in (150e3, 1e6, 5e6, 30e6)]].round(2).to_string(index=False))

if "--check" in sys.argv:
    random = pd.DataFrame(np.asarray(pc.experimental_designer.distribution.getSample(2000)), columns=samples.columns)
    monte_carlo = insertion_loss(random, "emi_filter_mc.cir").pivot(index="frequency", columns="step", values="IL")
    lower, upper = np.percentile(monte_carlo, [2.5, 97.5], axis=1)
    error = np.maximum(np.abs(summary["lower"] - lower), np.abs(summary["upper"] - upper))
    print(f"Difference of the 95% limits from Monte Carlo: at most {error.max():.2f} dB, median {error.median():.2f} dB")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2"})
figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, layout="constrained")
top.fill_between(summary["MHz"], summary["lower"], summary["upper"], color="#257de0", alpha=0.25, linewidth=0,
                 label="95% of the filters")
top.plot(summary["MHz"], mean, color="#257de0", linewidth=2, label="Mean")
top.set(ylabel="Insertion loss (dB)", title="Insertion loss with component tolerances")
top.legend(frameon=False, loc="upper left")
lines = {  # name: color, label and its position (MHz, index)
    "Lf": ("#257de0", "Choke inductance", 0.5, 0.81),
    "Cw": ("#f47230", "Winding capacitance", 8, 0.59),
    "Cf": ("#00b894", "Capacitance", 0.5, 0.26),
    "ESL": ("#f2a600", "Capacitor ESL", 5.8, 0.81),
}
for name, (color, label, x, y) in lines.items():
    bottom.plot(summary["MHz"], summary[name], color=color, linewidth=2)
    bottom.text(x, y, label)
bottom.set(xscale="log", xlim=(0.15, 30), ylim=(0, 1), xlabel="Frequency (MHz)", ylabel="Total Sobol index",
           title="Which tolerance causes the spread (interactions included)")
bottom.set_xticks([0.15, 0.5, 1, 5, 10, 30], ["0.15", "0.5", "1", "5", "10", "30"])
figure.savefig("emi_filter.png", dpi=200)

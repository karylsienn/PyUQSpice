import math
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
import warnings

import numpy as np
import pandas as pd

from pyuqspice.ltspicer.logfile import FourierAnalysisReader, MeasurementReader, parse_number, parse_value
from pyuqspice.ltspicer.readers import parse_and_save
from pyuqspice.ltspicer.runners import NGSpiceRunner
from pyuqspice.ltspicer.sweepers import NGSpiceSweeper

try:
    NGSpiceRunner()
    HAS_NGSPICE = True
except FileNotFoundError:
    HAS_NGSPICE = False

# The lines with results are from the examples in the .MEAS reference of LTspice,
# https://analogdevicesinc.github.io/ltspice-reference/ai_ref/MEAS-REFERENCE.html
LTSPICE = """\
    Circuit: * C:\\circuits\\r=1.asc

    Direct Newton iteration for .op point succeeded.
    amplitude_1khz: V(out) =(0.707451061927,-44.9720966632°) at 1000
    cartesian: V(out) =(0.500487005022,-0.499999762826) at 1000
    gain_10khz: mag(V(out)) =(-20.0348374361dB,0°) at 10000
    phase_1khz: ph(V(out)) =(44.9720966632,180°) at 1000
    cutoff_freq: mag(V(out)) =1/sqrt(2) AT 1000.97471156
    cutoff_freq4: im(V(out)) =-.499999 AT 1000.14647293
    noise_1hz: V(onoise) =1.28741728389e-08 at 1
    ratio: {noise_1kHz/noise_10kHz}=9.95077374649
    vavg: AVG(V(out))=-5.23019451152e-006 FROM 0.00055 TO 0.0006
    tdelay=4.8e-005 FROM 0.002 TO 0.002048
    Measurement "missing" FAIL'ed

    Date: Wed Dec 23 12:05:26 2026
    Total elapsed time: 0.029 seconds.
    tnom = 27
    temp=27
    method = trap
    """

LTSPICE_STEPPED = """\
    Circuit: * test
    .step rval=1000 model=NMOS1
    .step rval=5k model=NMOS2
    .step rval=-1e-005 model=NMOS3

    Measurement: noise_1hz
      step\tV(onoise) \tat
         1\t4.07137212832e-09\t1
         2\t9.1037559713e-09\t1
         3\t1.28741728389e-08\t1

    Measurement: integrated_noise
      step\tINTEG(V(onoise))\tFROM\tTO
         1\t1.60878171491e-07\t1\t100000
         3\t1.6087915769e-07\t1\t100000

    Date: Wed Dec 23 12:05:26 2026
    """

LTSPICE_FOURIER = """\
    .step r=1
    N-Period=1
    Fourier components of V(out)
    DC component:-0.00440825

    Harmonic\tFrequency\t Fourier \tNormalized\t Phase  \tNormalized
     Number \t  [Hz]   \tComponent\t Component\t[degree]\tPhase [deg]
        1   \t1.000e+3\t7.786e-1\t1.000e+0\t  -89.93°\t    0.00°
        2   \t2.000e+3\t3.647e-4\t4.684e-4\t  177.69°\t   87.76°
    {distortion}

    .step r=2
    Fourier components of V(out)
    DC component:0.5
        1   \t1.000e+3\t2.777e-1\t1.000e+0\t  -89.74°\t    0.00°
    {distortion}
    """


class LogFileTest(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def write(self, text, name="test.log", encoding="utf8"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding=encoding) as file:
            file.write(textwrap.dedent(text))
        return path


class NumberTests(unittest.TestCase):

    def test_numbers(self):
        for text, value in {"-1.25e-006": -1.25e-6, "+3": 3, ".5": 0.5, "4.7k": 4700, "10Meg": 1e7, "2m": 2e-3,
                            "-3µ": -3e-6, "1.5uF": 1.5e-6, "inf": math.inf}.items():
            self.assertAlmostEqual(parse_number(text), value, msg=text, delta=abs(value) * 1e-12)
        for text in ("1/sqrt(2)", "vmax", "", "2N3904"):
            with self.assertRaises(ValueError):
                parse_number(text)

    def test_complex_values(self):
        self.assertAlmostEqual(parse_value("(20dB,90°)"), 10j)
        self.assertAlmostEqual(parse_value("(2,-90°)"), -2j)
        self.assertEqual(parse_value("(0.5,-1e-3)"), 0.5 - 1e-3j)
        self.assertIsInstance(parse_value("(-6dB,0°)"), float)


class LTspiceMeasurementTests(LogFileTest):

    def test_results(self):
        for encoding in ("utf8", "utf-16 le", "utf-16", "cp1252"):
            reader = MeasurementReader(self.write(LTSPICE, encoding=encoding))
            df = reader.get_pandas(limits=True)
            self.assertEqual(len(df), 1)
            self.assertEqual(reader.names, [
                "amplitude_1khz", "cartesian", "gain_10khz", "phase_1khz", "cutoff_freq", "cutoff_freq4",
                "noise_1hz", "ratio", "vavg", "tdelay", "missing"])
            row = df.iloc[0]
            self.assertAlmostEqual(row["amplitude_1khz"], row["cartesian"], places=4)
            self.assertAlmostEqual(row["gain_10khz"], 0.0996, places=4)
            self.assertAlmostEqual(row["phase_1khz"], -44.9720966632)
            # For a condition the result is the frequency
            self.assertEqual(row["cutoff_freq"], 1000.97471156)
            self.assertEqual(row["cutoff_freq4"], 1000.14647293)
            self.assertEqual(row["noise_1hz"], 1.28741728389e-08)
            self.assertEqual(row["noise_1hz_at"], 1)
            self.assertEqual(row["ratio"], 9.95077374649)
            self.assertEqual(row["vavg"], -5.23019451152e-06)
            self.assertEqual((row["vavg_from"], row["vavg_to"]), (0.00055, 0.0006))
            self.assertEqual(row["tdelay"], 4.8e-05)
            self.assertTrue(math.isnan(row["missing"]))

    def test_steps(self):
        df = MeasurementReader(self.write(LTSPICE_STEPPED)).get_pandas()
        self.assertEqual(list(df.columns), ["step", "rval", "model", "noise_1hz", "integrated_noise"])
        self.assertEqual(list(df["rval"]), [1000, 5000, -1e-5])
        self.assertEqual(list(df["model"]), ["NMOS1", "NMOS2", "NMOS3"])
        self.assertEqual(list(df["noise_1hz"]), [4.07137212832e-09, 9.1037559713e-09, 1.28741728389e-08])
        # A missing row must not shift the others
        np.testing.assert_array_equal(df["integrated_noise"], [1.60878171491e-07, math.nan, 1.6087915769e-07])

    def test_log_without_measurements(self):
        reader = MeasurementReader(self.write("Circuit: * test\ntemp = 27\n"))
        self.assertEqual(list(reader.get_pandas().columns), ["step"])

    def test_save(self):
        path = self.write(LTSPICE_STEPPED)
        parse_and_save("MeasurementReader", path, "")
        self.assertEqual(len(pd.read_csv(os.path.join(self.folder, "test.csv"))), 3)


class LTspiceFourierTests(LogFileTest):

    def test_harmonics_and_distortion(self):
        for distortion in ("Total Harmonic Distortion: 0.046891%(0.048766%)",
                           "Partial Harmonic Distortion: 0.046891%\n    Total Harmonic Distortion:   0.048766%"):
            reader = FourierAnalysisReader(self.write(LTSPICE_FOURIER.format(distortion=distortion)))
            df = reader.get_pandas()
            self.assertEqual(list(df.columns), ["step", "r", "signal", "harmonic", "frequency", "magnitude",
                                                "normalized", "phase", "normalized_phase"])
            self.assertEqual(list(df.iloc[1]), [1, 1, "V(out)", 2, 2000, 3.647e-4, 4.684e-4, 177.69, 87.76])
            self.assertEqual(list(df["r"]), [1, 1, 2])
            summary = reader.get_distortion()
            self.assertEqual(list(summary["dc"]), [-0.00440825, 0.5])
            self.assertEqual(list(summary["thd"]), [0.046891] * 2)
            self.assertEqual(list(summary["thd_all"]), [0.048766] * 2)


class ParameterNameTests(LogFileTest):

    def test_fourier_with_parameters_named_like_its_columns(self):
        log = LTSPICE_FOURIER.format(distortion="Total Harmonic Distortion: 0.1%(0.2%)").replace(
            ".step r=", ".step step=7 phase=8 r=")
        reader = FourierAnalysisReader(self.write(log))
        for df in (reader.get_pandas(), reader.get_distortion()):
            self.assertTrue(df.columns.is_unique)
            self.assertTrue((df["step_param"] == 7).all())
            self.assertEqual(sorted(set(df["step"])), [1, 2])
        self.assertTrue((reader.get_pandas()["phase_param"] == 8).all())


class LTspice26Tests(unittest.TestCase):
    """The log of a real simulation of an RC filter (sine of 1 V and 1 kHz, 100 nF) with three steps."""

    FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_files", "Logs")
    LOG = os.path.join(FOLDER, "ltspice26_stepped_tran.log")
    AMPLITUDES = 1 / np.sqrt(1 + (2 * np.pi * 1e3 * np.array([1e3, 2e3, 5e3]) * 100e-9) ** 2)

    def test_measurements(self):
        df = MeasurementReader(self.LOG).get_pandas()
        self.assertEqual(list(df.columns), ["step", "r", "vmax", "vavg", "tcross", "never"])
        self.assertEqual(list(df["r"]), [1000, 2000, 5000])
        np.testing.assert_allclose(df["vavg"], 0, atol=1e-5)
        self.assertEqual(df["tcross"][2], 0.00124118243467)
        self.assertTrue(df["never"].isna().all())

    def test_ac_measurements(self):
        df = MeasurementReader(os.path.join(self.FOLDER, "ltspice26_stepped_ac.log")).get_pandas()
        rc = df["r"] * 100e-9
        np.testing.assert_allclose(df["gain"], 1 / (1 + 2j * np.pi * 1e3 * rc), rtol=1e-4)
        np.testing.assert_allclose(df["fc"], 1 / (2 * np.pi * rc), rtol=1e-3)

    def test_fourier(self):
        reader = FourierAnalysisReader(self.LOG)
        df = reader.get_pandas()
        self.assertEqual(list(df["step"]), [1] * 9 + [2] * 9 + [3] * 9)
        first = df[df["harmonic"] == 1]
        self.assertEqual(list(first["r"]), [1000, 2000, 5000])
        np.testing.assert_allclose(first["magnitude"], self.AMPLITUDES, rtol=1e-3)
        summary = reader.get_distortion()
        self.assertEqual(list(summary["dc"]), [-6.49777e-10, -7.0622e-10, 1.44952e-09])
        self.assertEqual(list(summary["thd_all"]), [0, 0.000632, 0.001182])


@unittest.skipUnless(HAS_NGSPICE, "NGSpice is not installed")
class NGSpiceLogTests(LogFileTest):

    NETLIST = """\
        * RC filter
        V1 in 0 AC 1 SIN(0.5 1 1k)
        R1 in out {r}
        C1 out 0 100n
        .tran 1u 10m
        .meas tran vavg AVG v(in) from=5m to=10m
        .meas tran low WHEN v(out)=LEVEL CROSS=1
        .meas tran delay TRIG v(in) VAL=0.5 RISE=6 TARG v(out) VAL=0.5 RISE=6
        .end
        """

    def test_measurements_of_a_sweep(self):
        # The second sample never reaches 1 V
        path = self.write(self.NETLIST.replace("LEVEL", "1"), "sweep.cir")
        resistances = np.array([1e3, 1e4, 500])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            NGSpiceSweeper().add_sweep(path, pd.DataFrame({"r": resistances}))
        result = NGSpiceRunner().run(path)
        df = result.read_measurements().get_pandas(limits=True)
        self.assertEqual(list(df["step"]), [1, 2, 3])
        np.testing.assert_allclose(df["r"], resistances)
        np.testing.assert_allclose(df["vavg"], 0.5, atol=1e-3)
        np.testing.assert_array_equal(np.isnan(df["low"]), [False, True, False])
        # Phase of the filter, after the start has settled
        expected = np.arctan(2 * np.pi * 1e3 * resistances * 100e-9) / (2 * np.pi * 1e3)
        np.testing.assert_allclose(df["delay"][[0, 2]], expected[[0, 2]], rtol=0.01)
        np.testing.assert_allclose(df["delay_to"] - df["delay_from"], df["delay"], rtol=1e-3)
        self.assertEqual(len(result.read().get_steps()), 3)

    def sweep(self, netlist, samples):
        path = self.write(netlist, "sweep.cir")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            NGSpiceSweeper().add_sweep(path, pd.DataFrame(samples))
        return NGSpiceRunner().run(path)

    def test_results_after_failed_measurements(self):
        netlist = """\
            * RC filter
            V1 in 0 SIN(0 1 1k)
            R1 in out {r}
            C1 out 0 100n
            .tran 1u 10m
            .meas tran bad FIND V(no_such_node) AT=1m
            .meas tran late MAX V(out)
            .meas tran unknown DERIV V(out) AT=99
            .meas tran never TRIG V(out) VAL=5 RISE=1 TARG V(out) VAL=6 RISE=1
            .meas tran no_value param='nothing+1'
            .meas tran a_name_with_more_than_twenty_characters MIN V(out)
            .meas tran after AVG V(out)
            .end
            """
        df = self.sweep(netlist, {"r": [1e3, 2e3]}).read_measurements().get_pandas()
        self.assertEqual(list(df["step"]), [1, 2])
        self.assertTrue(df[["bad", "unknown", "never", "no_value"]].isna().all(axis=None))
        np.testing.assert_allclose(df["late"], [0.862, 0.694], atol=1e-3)
        np.testing.assert_allclose(df["a_name_with_more_than_twenty_characters"], [-0.847, -0.622], atol=1e-2)
        self.assertTrue(df["after"].notna().all())

    def test_printed_values_are_not_measurements(self):
        # Names of 1, 19 (the equals sign is at the same position as for a measurement) and 21 characters
        names = ["a", "b" * 19, "c" * 21]
        for number in ("123", "-123"):
            lines = [f".meas tran {name} MAX V(out)" for name in names] + [".control", "run"]
            for name in names + ["d", "e" * 19, "f" * 21]:
                lines += [f"let {name}={number}", f"print {name}"]
            netlist = "\n".join(["* RC filter", "V1 in 0 SIN(0 1 1k)", "R1 in out 1k", "C1 out 0 100n", ".tran 1u 10m",
                                 *lines, "write print.raw", "quit", ".endc", ".end", ""])
            df = NGSpiceRunner().run(self.write(netlist, "print.cir")).read_measurements().get_pandas()
            self.assertEqual(list(df.columns), ["step", *names])
            np.testing.assert_allclose(df[names], 0.862, atol=1e-3)

    def test_names_used_twice(self):
        netlist = """\
            * RC filter
            .param r=1k r_meas=100 step=1
            V1 in 0 SIN(0 1 1k)
            R1 in out {r+r_meas+step}
            C1 out 0 100n
            .tran 1u 10m
            .meas tran r MAX V(out)
            .meas tran step MIN V(out)
            .meas tran r_at AVG V(out)
            .end
            """
        samples = {"r": [1e3, 2e3], "r_meas": [100, 200], "step": [5, 6]}
        reader = self.sweep(netlist, samples).read_measurements()
        for limits in (False, True):
            df = reader.get_pandas(limits=limits)
            self.assertTrue(df.columns.is_unique)
            self.assertEqual(list(df["step"]), [1, 2])
            self.assertEqual(list(df["step_param"]), samples["step"])
            self.assertEqual(list(df["r"]), samples["r"])
            self.assertEqual(list(df["r_meas"]), samples["r_meas"])
            self.assertTrue((df["r_meas2"] > 0).all() and (df["r_meas2"] < 1).all())
            self.assertTrue((df["step_meas"] < 0).all())
        self.assertTrue((df["r_at"] > 0).all())  # The time of the maximum
        self.assertIn("r_at_meas", df)

    def test_fourier(self):

        netlist = "* t\nV1 a 0 PULSE(-1 1 0 1n 1n 0.5m 1m)\nR1 a 0 1k\n.tran 1u 3m\n.four 1k v(a)\n.end\n"
        self.write(netlist, "four.cir")
        subprocess.run([NGSpiceRunner()._path, "-b", "-o", "four.log", "four.cir"], cwd=self.folder,
                       stdout=subprocess.DEVNULL, check=True)
        reader = FourierAnalysisReader(os.path.join(self.folder, "four.log"))
        df = reader.get_pandas()
        # A square wave: 4 / (pi n) for odd harmonics
        np.testing.assert_allclose(df["magnitude"][[0, 2, 4]], 4 / np.pi / np.array([1, 3, 5]), rtol=0.01)
        np.testing.assert_allclose(df["normalized"][[0, 2, 4]], [1, 1 / 3, 1 / 5], rtol=0.01)
        self.assertAlmostEqual(reader.get_distortion()["thd"][0], 42.9, delta=1)


if __name__ == "__main__":
    unittest.main()

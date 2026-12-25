import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import unittest.mock
import warnings

import numpy as np
import pandas as pd

from pyuqspice.ltspicer.pathfinder import LTPathFinder, find_executable
from pyuqspice.ltspicer.rawfile import RawFileError, analysis_from_plotname
from pyuqspice.ltspicer.readers import NetlistReader, RawReader
from pyuqspice.ltspicer.runners import RUNNERS, NGSpiceRunner, SimulationError, SpiceRunner, get_runner
from pyuqspice.ltspicer.sweepers import NGSpiceSweeper, Sweeper

TEST_FILES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_files")
NGSPICE_RAW = os.path.join(TEST_FILES, "NGSpice", "rc_all_analyses.raw")
STEPPED_RAW = os.path.join(TEST_FILES, "Transient", "simple_resistor_stepped_copy.raw")


def is_installed(simulator):
    """If the variable with the path is set, a missing simulator is an error and not a reason to skip."""
    try:
        get_runner(simulator)
    except FileNotFoundError:
        if os.environ.get(RUNNERS[simulator].env_variable):
            raise
        return False
    return True


def section(plotname, flags, names, npoints, title=True, command=None, kind="Binary", encoding="utf8"):
    """Header of a raw file, up to the data."""
    lines = ["Title: * test", "Date: Wed Dec 23 12:05:26  2026"] if title else []
    lines += [f"Plotname: {plotname}", f"Flags: {flags}", f"No. Variables: {len(names)}", f"No. Points: {npoints}   "]
    lines += [f"Command: {command}"] if command else []
    lines += ["Variables:"] + [f"\t{i}\t{name}\t{kind_}" for i, (name, kind_) in enumerate(names)] + [f"{kind}:", ""]
    return "\n".join(lines).encode(encoding)


TIME = [("time", "time"), ("V(a)", "voltage"), ("V(b)", "voltage")]
FREQUENCY = [("frequency", "frequency"), ("V(a)", "voltage"), ("V(b)", "voltage")]


class TemporaryFolderTest(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def write(self, name, content):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as file:
            file.write(content if isinstance(content, bytes) else textwrap.dedent(content).encode())
        return path


class LayoutTests(TemporaryFolderTest):
    """Files of each simulator, written here byte by byte."""

    def setUp(self):
        super().setUp()
        self.x = np.array([0, 1e-3, 3e-3, 7e-3])
        self.data = np.arange(8).reshape(4, 2) + 0.5

    def rows(self, xtype, datatype, x=None, data=None):
        rows = np.empty(4, dtype=[("x", xtype), ("d", datatype, (2,))])
        rows["x"] = self.x if x is None else x
        rows["d"] = self.data if data is None else data
        return rows.tobytes()

    def check(self, content, data=None, **kwargs):
        reader = RawReader(self.write("test.raw", content), **kwargs)
        np.testing.assert_allclose(reader.get_x(), self.x)
        np.testing.assert_allclose(reader._data, self.data if data is None else data)
        return reader

    def test_ltspice_single_precision(self):
        header = section("Transient Analysis", "real forward", TIME, 4, command="LTspice", encoding="utf-16 le")
        reader = self.check(header + self.rows("<f8", "<f4"))
        self.assertEqual(reader.get_trace("V(a)").dtype, np.dtype("<f4"))

    def test_ltspice_double_precision(self):
        for flags in ("real forward double", "real forward"):  # Has to work even without the flag
            header = section("Transient Analysis", flags, TIME, 4, command="LTspice", encoding="utf-16 le")
            self.check(header + self.rows("<f8", "<f8"))

    def test_ltspice_compressed_points_have_negative_time(self):
        header = section("Transient Analysis", "real forward", TIME, 4, command="LTspice")
        self.check(header + self.rows("<f8", "<f4", x=self.x * [1, -1, 1, -1]))

    def test_ltspice_fast_access(self):
        header = section("Transient Analysis", "real forward FastAccess", TIME, 4, command="LTspice")
        content = self.x.astype("<f8").tobytes() + self.data.astype("<f4").tobytes("F")
        self.check(header + content)

    def test_unknown_simulator_with_single_precision(self):
        self.check(section("Transient Analysis", "real", TIME, 4) + self.rows("<f8", "<f4"))

    def test_qspice_has_real_frequency(self):
        header = section("AC Analysis", "complex", FREQUENCY, 4, command="QSPICE80")
        self.check(header + self.rows("<f8", "<c16", data=self.data * 1j), data=self.data * 1j)

    def test_ngspice_garbage_in_imaginary_frequency(self):
        header = section("AC Analysis", "complex", FREQUENCY, 4)
        self.check(header + self.rows("<c16", "<c16", x=self.x + 1e300j))

    def test_xyce_steps(self):
        # Title and date only once, the parameters in the plot name, and text after the data
        content = b""
        for step in range(3):
            name = f"Step Analysis: Step {step + 1} of 3 params:  name = R1 value = {step}  Transient Analysis"
            content += section(name, "real", TIME, 4, title=step == 0) + self.rows("<f8", "<f8", data=self.data + step)
        reader = RawReader(self.write("test.raw", content + b"End of Xyce(TM) Simulation\n"))
        self.assertEqual(reader.analyses, ["transient"])
        self.assertEqual(reader.get_steps(), {f"step{i + 1}": {"start": 4 * i, "n": 4} for i in range(3)})
        np.testing.assert_allclose(reader.get_trace("V(b)", step=3), self.data[:, 1] + 2)
        self.assertEqual(reader.header["No. Points"], 12)

    def test_ascii(self):
        for newline in ("\n", "\r\n"):
            rows = "".join(f"{i}\t\t{x!r}\n\t{a!r}\n\t{b!r}\n\n" for i, (x, (a, b))
                           in enumerate(zip(self.x.tolist(), self.data.tolist())))
            content = section("Transient Analysis", "real", TIME, 4, kind="Values") + rows.encode()
            self.check(content.replace(b"\n", newline.encode()))

    def test_ascii_complex(self):
        for frequency in ("{}, 0.0", "{}"):  # QSPICE writes a real frequency
            rows = "".join(f"{i}\t\t{frequency.format(x)}\n\t{a},{b}\n\t{b},{a}\n" for i, (x, (a, b))
                           in enumerate(zip(self.x.tolist(), self.data.tolist())))
            content = section("AC Analysis", "complex", FREQUENCY, 4, kind="Values") + rows.encode()
            a, b = self.data.T
            self.check(content + b"End of Xyce(TM) Simulation\n", data=np.column_stack((a + 1j * b, b + 1j * a)))

    def test_zeros_are_not_the_end_of_the_file(self):
        header = section("Transient Analysis", "real forward", TIME, 4, command="LTspice", encoding="utf-16 le")
        self.data[2:] = 0
        self.x[:] = [1e-3, 2e-3, 0, 0]
        self.check(header + self.rows("<f8", "<f8"))

    def test_ascii_complex_without_axis(self):
        names = [("pole(1)", "voltage"), ("pole(2)", "voltage")]
        content = section("Pole-Zero Analysis", "complex", names, 1, kind="Values") + b"0\t\t-1.0,2.0\n\t-1.0,-2.0\n"
        reader = RawReader(self.write("test.raw", content))
        np.testing.assert_array_equal(reader.get_numpy(), [[1, -1 + 2j, -1 - 2j]])

    def test_ascii_incomplete_with_a_message(self):
        for npoints in ("", 9):  # Xyce leaves the number empty when it is interrupted
            content = section("Transient Analysis", "real", TIME[:2], npoints, kind="Values")
            content += b"0\t\t0.0\n\t1.5\n1\t\t0.1\n\t2.5\nSimulation aborted\n"
            with self.assertWarnsRegex(UserWarning, "incomplete"):
                reader = RawReader(self.write("test.raw", content))
            np.testing.assert_array_equal(reader.get_numpy(), [[0, 1, 1.5], [0.1, 1, 2.5]])

    def test_only_the_axis(self):
        header = section("Transient Analysis", "real", TIME[:1], 4)
        reader = RawReader(self.write("test.raw", header + self.x.astype("<f8").tobytes()))
        self.assertEqual(list(reader.get_pandas().columns), ["time", "step"])
        self.assertEqual(reader.get_numpy().shape, (4, 2))

    def test_incomplete_file(self):
        header = section("Transient Analysis", "real forward", TIME, 9, command="LTspice")
        with self.assertWarnsRegex(UserWarning, "incomplete"):
            self.check(header + self.rows("<f8", "<f4") + b"\1\2\3")

    def test_not_a_raw_file(self):
        with self.assertRaises(RawFileError):
            RawReader(self.write("test.raw", "Some text"))
        with self.assertRaises(RawFileError):
            RawReader(self.write("test.raw", "Title: only\nPlotname: a header\n"))

    def test_nested_and_downward_dc_sweeps(self):
        names = [("v-sweep", "voltage"), ("V(a)", "voltage"), ("V(b)", "voltage")]
        header = section("DC transfer characteristic", "real", names, 4)
        reader = RawReader(self.write("test.raw", header + self.rows("<f8", "<f8", x=[1, -1, 1, -1])))
        self.assertEqual(len(reader.get_steps()), 2)
        np.testing.assert_array_equal(reader.get_x(), [1, -1, 1, -1])  # The sign must be kept
        self.assertEqual(list(reader.get_pandas().columns), ["v-sweep", "step", "V(a)", "V(b)"])

    def test_memmap(self):
        header = section("Transient Analysis", "real", TIME, 4)
        reader = self.check(header + self.rows("<f8", "<f8"), memmap=True)
        del reader  # Windows cannot remove a mapped file


class SelectionTests(unittest.TestCase):

    def setUp(self):
        self.reader = RawReader(STEPPED_RAW)

    def test_trace_is_a_read_only_view(self):
        trace = self.reader.get_trace("I(R1)")
        self.assertTrue(np.shares_memory(trace, self.reader._data))
        with self.assertRaises(ValueError):
            trace[0] = 1

    def test_data_follow_the_order_of_columns(self):
        names = ["I(V1)", "V(n001)", "I(R1)"]
        expected = [self.reader.get_trace(name) for name in names]
        for interpolated in (False, True):  # The traces are constant, so it does not change them
            df = self.reader.get_pandas(columns=names, interpolated=interpolated)
            self.assertEqual(list(df.columns), ["time", "step"] + names)
            np.testing.assert_allclose(df[names].to_numpy().T, expected, rtol=1e-6)

    def test_interpolation_of_the_last_column(self):
        df = self.reader.get_pandas(columns="I(V1)", interpolated=True, n=3)
        self.assertEqual(df.shape, (9, 3))

    def test_names_ignore_case_and_keep_the_requested_spelling(self):
        df = self.reader.get_pandas(columns=("v(N001)",), steps=2)
        self.assertEqual(list(df.columns), ["time", "step", "v(N001)"])
        self.assertEqual(set(df["step"]), {2})

    def test_unknown_column_before_a_known_one(self):
        with self.assertWarnsRegex(UserWarning, "nothing"):
            df = self.reader.get_pandas(columns=["nothing", "I(R1)"])
        self.assertEqual(list(df.columns), ["time", "step", "I(R1)"])

    def test_operating_point_of_ltspice(self):
        reader = RawReader(os.path.join(TEST_FILES, "Transient", "simple_resistor_ver2.op.raw"))
        self.assertEqual(reader.get_analysis_type(), "op")
        df = reader.get_pandas()
        self.assertEqual(list(df.columns), ["step", "V(n001)", "I(R1)", "I(V1)"])
        np.testing.assert_allclose(df.to_numpy(), [[1, 4, 4, -4]])
        np.testing.assert_allclose(reader.get_numpy(), df.to_numpy())


class NGSpiceFileTests(unittest.TestCase):
    """A real file with all analyses. The expected values are calculated by hand."""

    def read(self, analysis):
        return RawReader(NGSPICE_RAW, analysis=analysis)

    def test_list_of_analyses(self):
        with self.assertWarnsRegex(UserWarning, "several analyses"):
            reader = RawReader(NGSPICE_RAW)
        self.assertEqual(set(reader.analyses), {"ac", "dc", "op", "transient", "pz", "tf", "noise",
                                                "integrated noise", "sens"})
        self.assertEqual(reader.select("op").get_analysis_type(), "op")
        with self.assertRaises(ValueError):
            reader.select("sp")

    def test_op(self):
        self.assertAlmostEqual(self.read("op").get_trace("V(out)")[0], 0.5, places=6)

    def test_dc(self):
        reader = self.read("dc")
        np.testing.assert_allclose(reader.get_x(), [1, 0.5, 0, -0.5, -1], atol=1e-12)
        np.testing.assert_allclose(reader.get_trace("v(out)"), reader.get_x() / 2, atol=1e-9)

    def test_ac(self):
        reader = self.read("ac")
        expected = 0.5 / (1 + 2j * np.pi * reader.get_x() * 500 * 100e-9)
        np.testing.assert_allclose(reader.get_trace("v(out)"), expected, rtol=1e-6)

    def test_x_axis_is_not_copied(self):
        for memmap in (False, True):
            for analysis in ("ac", "dc", "noise"):
                with self.subTest(analysis=analysis, memmap=memmap):
                    reader = RawReader(NGSPICE_RAW, analysis=analysis, memmap=memmap)
                    stored = reader._plots[0].x_raw
                    self.assertTrue(np.shares_memory(reader.get_x(), stored))
                    self.assertFalse(reader.get_x().flags.writeable)

    def test_noise(self):
        # Thermal noise of 500 Ohm, sqrt(4kTR), at low frequency
        noise = self.read("noise").get_trace("onoise_spectrum")[0]
        self.assertAlmostEqual(noise * 1e9, np.sqrt(4 * 1.380649e-23 * 300.15 * 500) * 1e9, places=3)
        self.assertEqual(len(self.read("integrated noise").get_pandas()), 1)

    def test_transfer_function(self):
        self.assertAlmostEqual(self.read("tf").get_trace("v(transfer_function)")[0], 0.5, places=6)

    def test_pole(self):
        self.assertAlmostEqual(self.read("pz").get_pandas()["v(pole(1))"][0].real / -2e4, 1, places=6)

    def test_sensitivity(self):
        # d(R2 / (R1 + R2)) / dR1
        self.assertAlmostEqual(self.read("sens").get_trace("v(r1)")[0] / -2.5e-4, 1, places=5)

    def test_plot_names(self):
        for plotname, analysis in {
            "Noise Spectral Density - (V/Hz½ or A/Hz½)": "noise",
            "Transfer Function": "tf",
            "Step Analysis: Step 1 of 2 params:  name = R value = 1  AC Analysis": "ac",
            "DISTORTION - 3rd harmonic": "disto3",
            "Frequency Response Analysis": "fra",
            "SP Analysis": "sp",
            "Spectrum": "fft",
            "Something New": "something new",
        }.items():
            self.assertEqual(analysis_from_plotname(plotname), analysis)


class RunnerTests(TemporaryFolderTest):

    def test_path_finder(self):
        self.assertEqual(find_executable("Python", sys.executable), os.path.abspath(sys.executable))
        with self.assertRaisesRegex(FileNotFoundError, "SOME_VARIABLE"):
            find_executable("Nothing", env_variable="SOME_VARIABLE", commands=("no-such-command",))
        with self.assertRaises(ValueError):
            get_runner("nothing")

    @unittest.skipUnless(sys.platform == "linux", "Paths of wine")
    def test_ltspice_in_wine(self):
        self.addCleanup(os.environ.update, {"HOME": os.environ.get("HOME", "")})
        os.environ["HOME"] = self.folder
        path = os.path.join(self.folder, ".wine", "drive_c", "Program Files", "LTC", "LTspiceXVII", "XVIIx64.exe")
        os.makedirs(os.path.dirname(path))
        with open(path, "w"):
            os.chmod(path, 0o644)  # Wine does not need the permission to execute it
        self.assertEqual(LTPathFinder.find_exe_ltspice_path(), path)
        runner = get_runner("ltspice")
        self.assertEqual(runner._command(self.folder, "a b.net", "a b.raw", "a b.log", False), ["wine", path, "-b", "a b.net"])

    @unittest.skipIf(sys.platform == "win32", "Paths of macOS")
    def test_ltspice_for_macos(self):
        contents = os.path.join(os.path.realpath(self.folder), "LTspice.app", "Contents")
        program = os.path.join(contents, "MacOS", "LTspice")
        wine = os.path.join(contents, "SharedSupport", "ltspice", "bin", "wine")
        for path in (program, wine):
            os.makedirs(os.path.dirname(path))
        self.write(program, "")
        with unittest.mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(LTPathFinder.launch_command(program), [program])  # Older versions
            self.write(wine, "")
            command = LTPathFinder.launch_command(program)
        self.assertEqual((command[0], command[-1]), (wine, "C:\\Program Files\\ADI\\LTspice\\LTspice.exe"))

    def test_old_raw_file_is_not_a_result(self):
        class DoesNothing(SpiceRunner):
            name = "Nothing"

            @classmethod
            def _find(cls, path):
                return sys.executable

            def _command(self, folder, file, raw, log, ascii):
                return [self._path, "-c", "print('hello')"]

        netlist = self.write("test.cir", "* title\n")
        self.write("test.raw", "old")
        self.write("test.log", "old message")
        with self.assertRaisesRegex(SimulationError, "did not create test.raw\\.\nhello$"):
            DoesNothing().run(netlist)


    @unittest.skipIf(sys.platform == "win32", "Needs a file with the permission to execute it")
    def test_relative_entry_in_path(self):
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(os.environ.update, {"PATH": os.environ["PATH"]})
        os.makedirs(os.path.join(self.folder, "bin"))
        os.chmod(self.write(os.path.join("bin", "some-simulator"), ""), 0o755)
        os.chdir(self.folder)
        os.environ["PATH"] = "bin"
        self.assertTrue(os.path.isabs(find_executable("Some", commands=("some-simulator",))))

    def test_command_line(self):
        output = os.path.join(self.folder, "out.csv")
        for steps, rows in (([], 12), (["--steps", "1", "3"], 8)):
            subprocess.run([sys.executable, "-m", "pyuqspice.ltspicer.readers", "-r", "RawReader",
                            "-f", STEPPED_RAW, "-o", output, *steps], check=True, stdout=subprocess.DEVNULL)
            self.assertEqual(len(pd.read_csv(output)), rows)


class SweeperTests(TemporaryFolderTest):

    def test_netlist_with_byte_order_mark(self):
        path = self.write("test.net", "* title\n.end\n".encode("utf-16"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Sweeper().add_sweep(path, pd.DataFrame({"R": [10]}))
        with open(path, encoding="utf-16") as file:
            lines = file.read().splitlines()
        self.assertEqual((lines[0], lines[2], lines[-1]), ("* title", ".step param Rx list 1", ".end"))

    def test_sweep_is_before_the_end(self):
        for end in (".end ; done", ".END", ".end;"):
            path = self.write("test.net", f"* title\n.subckt a b\n.ends\n{end}\n")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Sweeper().add_sweep(path, pd.DataFrame({"R": [10]}))
            self.assertEqual(NetlistReader.read(path)[-1], end)

    def test_sweep_of_a_netlist_without_backanno(self):
        path = self.write("test.net", "* title\nR1 a 0 {R}\n.end\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sweeper = Sweeper()
            sweeper.add_sweep(path, pd.DataFrame({"R": [10, 20]}))
            self.assertEqual(NetlistReader.read(path)[3:5],
                             [".step param Rx list 1 2", ".param R table(Rx, 1,10,2,20)"])
            sweeper.clean(path)
        self.assertEqual(NetlistReader.read(path), ["* title", "R1 a 0 {R}", ".end"])


class RealSimulator:
    """Runs an RC filter in the simulator and compares the results with hand calculations."""

    simulator = None
    timeout = 120  # The first start of a simulator can be slow

    NETLIST = """\
        RC filter, a title without an asterisk
        V1 in 0 DC 1 AC 1 SIN(0 1 1k)
        R1 in out {r}
        C1 out 0 100n
        """
    STEPS = ".param r=1k\n.step param r list 1k 2k 5k\n"

    def simulate(self, commands, analysis, ascii=False, r="1k", name="My circuit.cir"):
        netlist = textwrap.dedent(self.NETLIST).replace("{r}", r)
        path = self.write(name, netlist + commands + "\n.end\n")
        return get_runner(self.simulator).run(path, ascii=ascii, timeout=self.timeout).read(analysis)

    def trace(self, reader, step=None):
        """V(out). Xyce leaves out the V( )."""
        names = {name.lower(): name for name in reader.get_pandas().columns}
        return reader.get_trace(names.get("v(out)") or names["out"], step)

    @staticmethod
    def expected_ac(frequency, r):
        return 1 / (1 + 2j * np.pi * frequency * r * 100e-9)

    def test_ac(self):
        for ascii in (False, True):
            with self.subTest(ascii=ascii):
                reader = self.simulate(".ac dec 5 10 1meg", "ac", ascii)
                self.assertEqual(b"Values:" in open(reader.raw_path, "rb").read().replace(b"\0", b""), ascii)
                x = reader.get_x()
                self.assertGreater(len(x), 24)
                np.testing.assert_allclose([x[0], x[-1]], [10, 1e6], rtol=1e-5)
                np.testing.assert_allclose(self.trace(reader), self.expected_ac(x, 1e3), rtol=1e-4)

    def test_transient(self):
        tau, omega = 1e-4, 2 * np.pi * 1e3
        for ascii in (False, True):
            with self.subTest(ascii=ascii):
                reader = self.simulate(".tran 10u 2m 0 10u", "transient", ascii)
                t = reader.get_x()
                self.assertTrue(np.all(np.diff(t) >= 0))
                np.testing.assert_allclose([t[0], t[-1]], [0, 2e-3], atol=1e-9)
                expected = (np.sin(omega * t) - omega * tau * (np.cos(omega * t) - np.exp(-t / tau))) \
                    / (1 + (omega * tau) ** 2)
                np.testing.assert_allclose(self.trace(reader), expected, atol=5e-3)

    def test_dc(self):
        for ascii in (False, True):
            with self.subTest(ascii=ascii):
                reader = self.simulate(".dc V1 -1 1 0.5", "dc", ascii)
                np.testing.assert_allclose(reader.get_x(), [-1, -0.5, 0, 0.5, 1], atol=1e-9)
                np.testing.assert_allclose(self.trace(reader), reader.get_x(), atol=1e-6)

    def test_operating_point(self):
        reader = self.simulate(".op", None)
        np.testing.assert_allclose(self.trace(reader), [1], atol=1e-6)

    def test_steps(self):
        reader = self.simulate(self.STEPS + ".ac dec 5 10 1meg", "ac", r="{r}")
        self.assertEqual(len(reader.get_steps()), 3)
        for step, r in enumerate((1e3, 2e3, 5e3), start=1):
            np.testing.assert_allclose(self.trace(reader, step), self.expected_ac(reader.get_x(step), r), rtol=1e-4)

    def test_transient_steps(self):
        reader = self.simulate(self.STEPS + ".tran 10u 2m 0 10u", "transient", r="{r}")
        self.assertEqual(len(reader.get_steps()), 3)
        for step in (1, 2, 3):
            t = reader.get_x(step)
            np.testing.assert_allclose([t[0], t[-1]], [0, 2e-3], atol=1e-9)

    def test_error(self):
        path = self.write("broken.cir", "* title\nV1 a 0 1\nX1 a 0 nothing\n.op\n.end\n")
        with self.assertRaisesRegex(SimulationError, "(?i)nothing"):
            get_runner(self.simulator).run(path, timeout=self.timeout)


@unittest.skipUnless(is_installed("xyce"), "Xyce is not installed")
class XyceTests(RealSimulator, TemporaryFolderTest):
    simulator = "xyce"
    STEPS = ".param r=1k\n.step r list 1k 2k 5k\n"


@unittest.skipUnless(is_installed("qspice"), "QSPICE is not installed")
class QSpiceTests(RealSimulator, TemporaryFolderTest):
    simulator = "qspice"


@unittest.skipUnless(is_installed("ltspice"), "LTspice is not installed")
class LTSpiceTests(RealSimulator, TemporaryFolderTest):
    simulator = "ltspice"

    def test_sweep(self):
        samples = pd.DataFrame({"r": [1e3, 2e3, 5e3]})
        for nominal in ("", ".param r=1k\n", ".param unused=1 r=1k\n"):
            with self.subTest(nominal):
                netlist = textwrap.dedent(self.NETLIST) + nominal + ".ac dec 5 10 1meg\n.backanno\n.end\n"
                path = self.write("sweep.net", netlist)
                Sweeper().add_sweep(path, samples)
                reader = get_runner("ltspice").run(path, timeout=self.timeout).read("ac")
                self.assertEqual(len(reader.get_steps()), 3)
                for step, r in enumerate(samples["r"], start=1):
                    np.testing.assert_allclose(reader.get_trace("V(out)", step),
                                               self.expected_ac(reader.get_x(step), r), rtol=1e-4)


@unittest.skipUnless(is_installed("ngspice"), "NGSpice is not installed")
class NGSpiceRealTests(RealSimulator, TemporaryFolderTest):
    simulator = "ngspice"
    test_steps = test_transient_steps = None  # There is no .step, see test_sweep in NGSpiceTests


@unittest.skipUnless(is_installed("ngspice"), "NGSpice is not installed")
class NGSpiceTests(TemporaryFolderTest):

    NETLIST = """\
        RC filter, a title without an asterisk
        .param r=1k
        V1 in 0 AC 1 DC 1
        R1 in out {r}
        C1 out 0 {cload}
        .ac dec 5 10 1meg
        .op
        .end
        """

    def test_run(self):
        path = self.write("My circuit.cir", self.NETLIST.replace("{cload}", "1n"))
        binary = NGSpiceRunner().run(path).read("ac").get_numpy()
        text = NGSpiceRunner().run(path, ascii=True).read("ac")
        self.assertIn(b"Values:", open(text.raw_path, "rb").read())
        np.testing.assert_allclose(text.get_numpy(), binary, rtol=1e-12)

    def test_format_wins_over_settings_of_the_user(self):
        # NGSpice for Windows is delivered with settings that choose text files
        home = os.path.join(self.folder, "home")
        os.mkdir(home)
        self.write(os.path.join("home", ".spiceinit"), "* my settings\nset filetype=ascii\n")
        environment = unittest.mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home})
        environment.start()
        self.addCleanup(environment.stop)
        path = self.write("test.cir", self.NETLIST.replace("{cload}", "1n"))
        for ascii in (False, True):
            result = NGSpiceRunner().run(path, ascii=ascii)
            with open(result.raw_path, "rb") as raw:
                self.assertEqual(b"Values:" in raw.read(), ascii)

    def test_failed_simulation(self):
        path = self.write("test.cir", "* title\nX1 a 0 nothing\n.op\n.end\n")
        with self.assertRaisesRegex(SimulationError, "unknown subckt"):
            NGSpiceRunner().run(path)

    def test_sweep(self):
        samples = pd.DataFrame({"r": [1e3, 2e3, 5e3], "cload": [1e-9, 3e-9, 2e-9]})
        path = self.write("sweep.cir", self.NETLIST)
        original = NetlistReader.read(path)
        sweeper = NGSpiceSweeper()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sweeper.add_sweep(path, samples)
            for _ in range(2):  # The second run must not add to the results of the first one
                reader = NGSpiceRunner().run(path).read("ac")
                self.assertEqual(len(reader.get_steps()), 3)
            self.assertEqual(len(reader.select("op").get_pandas()), 3)
            sweeper.clean(path)
        self.assertEqual(NetlistReader.read(path), original)
        for step, sample in enumerate(samples.itertuples(index=False), start=1):
            expected = 1 / (1 + 2j * np.pi * reader.get_x(step) * sample.r * sample.cload)
            np.testing.assert_allclose(reader.get_trace("V(out)", step), expected, rtol=1e-6)

    def test_failed_sample_stops_the_sweep(self):
        path = self.write("sweep.cir", "* title\nV1 a 0 1\nV2 a 0 {v}\n.op\n.end\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            NGSpiceSweeper().add_sweep(path, pd.DataFrame({"v": [2, 3]}))
        with self.assertRaisesRegex(SimulationError, "sample 1 failed"):
            NGSpiceRunner().run(path)


if __name__ == "__main__":
    unittest.main()

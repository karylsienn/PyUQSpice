import os
import tempfile
import unittest
import warnings

import pandas as pd

from pyuqspice.ltspicer.readers import NetlistReader
from pyuqspice.ltspicer.sweepers import ConstAdd, NGSpiceSweeper, Sweeper


class NetlistEditingTests(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "circuit.net")

    def write(self, text, encoding):
        with open(self.path, "wb") as netlist:
            netlist.write(text.encode(encoding))

    def test_adding_and_removing_a_sweep_keeps_the_netlist(self):
        lines = ["* title", "C1 a 0 1\u00b5", "R1 a 0 {R}", ".backanno", ".end"]
        for encoding in ("latin-1", "utf-8", "utf-16-le", "utf-16"):
            with self.subTest(encoding), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.write("\r\n".join(lines) + "\r\n", encoding)
                self.assertEqual(NetlistReader.read(self.path), lines)

                sweeper = Sweeper()
                sweeper.add_sweep(self.path, pd.DataFrame({"R": [1.5, 2.0], "L": [1e-9, 3e-9]}))
                self.assertEqual(NetlistReader.read(self.path), lines[:3] + [
                    sweeper.enter_line,
                    ".step param Rx list 1 2",
                    ".param R table(Rx, 1,1.5,2,2.0)",
                    ".param L table(Rx, 1,1e-09,2,3e-09)",
                    sweeper.exit_line] + lines[3:])

                sweeper.clean(self.path)
                self.assertEqual(NetlistReader.read(self.path), lines)

    def add(self, lines, samples, sweeper=None, **options):
        """Adds a sweep to the netlist and returns its lines without the marks of the sweeper."""
        self.write("\n".join(lines) + "\n", "utf-8")
        (sweeper or Sweeper()).add_sweep(self.path, pd.DataFrame(samples), **options)
        return self.read_without_marks()

    def read_without_marks(self):
        return [line for line in NetlistReader.read(self.path)
                if not line.startswith(("* Sweep added", "* Finished sweep", "* Set aside"))]

    def test_nominal_value_is_set_aside(self):
        step = ".step param Rx list 1 2"
        table = ".param r table(Rx, 1,1,2,2)"
        inside = [".subckt rc a b", ".param r=5", "R1 a b {r}", ".ends"]
        nested = [".subckt outer a b", *inside, ".param r=6", ".ends outer"]
        cases = {
            "single": ([".param r=1k"], [step, table]),
            "upper case and spaces": ([" .PARAM R = 1k ; nominal, x=3"], [step, table]),
            "several values": (
                [".param a=1 r=1k b={if(a==1, 2, 3)}"],
                [".param a=1", ".param b={if(a==1, 2, 3)}", step, table]),
            "expressions": ([".param r=2 * a w='r = 1' f(x, y)=x*y c = a>=2"],
                            [".param w='r = 1'", ".param f(x, y)=x*y", ".param c = a>=2", step, table]),
            "continued": (
                [".param a=1", "+ r=1k", "* a comment", "+ b=2"],
                ["* a comment", ".param a=1", ".param b=2", step, table]),
            "in a subcircuit": (inside, inside + [step, table]),
            "in nested subcircuits": (nested + [".param r=1k"], nested + [step, table]),
            "similar name": ([".param r1=1 rr=2 w={r}"], [".param r1=1 rr=2 w={r}", step, table]),
        }
        for name, (lines, expected) in cases.items():
            with self.subTest(name):
                lines = ["* title", *lines, ".end"]
                self.assertEqual(self.add(lines, {"r": [1, 2]}), ["* title", *expected, ".end"])
                self.assertTrue(Sweeper().clean(self.path))
                self.assertEqual(NetlistReader.read(self.path), lines)

    def test_ngspice_sweep_defines_missing_parameters(self):
        nested = [".subckt outer a b", ".subckt inner a b", ".ends inner", ".param r=6", ".ends outer"]
        for lines, added in ((nested, True), (nested + [".param c=1", "+ R = 1k"], False)):
            lines = self.add(["* title", *lines, ".end"], {"r": [1, 2]}, NGSpiceSweeper())
            self.assertEqual(".param r=1.0" in lines, added)

    def test_repeated_sweep_replaces_the_earlier_one(self):
        lines = ["* title", ".param r=1k c=1n", ".end"]
        for sweeper in (Sweeper, NGSpiceSweeper):
            with self.subTest(sweeper.__name__):
                expected = self.add(lines, {"c": [3, 4]}, sweeper())
                self.add(lines, {"r": [1, 2]}, sweeper())
                sweeper().add_sweep(self.path, pd.DataFrame({"c": [3, 4]}))
                self.assertEqual(self.read_without_marks(), expected)
                sweeper().clean(self.path)
                self.assertEqual(NetlistReader.read(self.path), lines)

    def test_two_sweeps_with_different_names(self):
        lines = ["* title", ".param r=1k c=1n l=1u", ".end"]
        self.add(lines, {"r": [1, 2]})
        Sweeper().add_sweep(self.path, pd.DataFrame({"c": [3, 4]}), sweep_param_name="Ry")
        self.assertEqual(self.read_without_marks(), [
            "* title", ".param l=1u", ".step param Rx list 1 2", ".param r table(Rx, 1,1,2,2)",
            ".step param Ry list 1 2", ".param c table(Ry, 1,3,2,4)", ".end"])
        with self.assertRaisesRegex(ValueError, "another sweep of: c"):
            Sweeper().add_sweep(self.path, pd.DataFrame({"C": [5]}), sweep_param_name="Rz")
        Sweeper().clean(self.path)
        self.assertEqual(NetlistReader.read(self.path), lines)

    def test_block_on_the_first_line_is_cleaned(self):
        sweeper, constants = Sweeper(), ConstAdd()
        for add, clean in ((lambda: sweeper.add_sweep(self.path, pd.DataFrame({"r": [1, 2]})), sweeper.clean),
                           (lambda: constants.add_constants(self.path, {"r": {"Value": 1}}), constants.clean)):
            self.write(".end\n", "utf-8")
            add()
            self.assertTrue(clean(self.path))
            self.assertEqual(NetlistReader.read(self.path), [".end"])

    def test_editing_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.add(["* title", ".end"], {"r": [1, 2]})
            Sweeper().clean(self.path)

    def test_empty_netlist(self):
        self.write("", "utf-8")
        self.assertEqual(NetlistReader.read(self.path), [])

    def test_missing_netlist(self):
        with self.assertRaises(FileNotFoundError):
            NetlistReader.read(self.path)

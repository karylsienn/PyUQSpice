import os
import tempfile
import unittest
import warnings

import pandas as pd

from pyuqspice.ltspicer.readers import NetlistReader
from pyuqspice.ltspicer.sweepers import Sweeper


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

    def test_empty_netlist(self):
        self.write("", "utf-8")
        self.assertEqual(NetlistReader.read(self.path), [])

    def test_missing_netlist(self):
        with self.assertRaises(FileNotFoundError):
            NetlistReader.read(self.path)

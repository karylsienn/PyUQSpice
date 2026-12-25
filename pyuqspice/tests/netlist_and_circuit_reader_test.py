import os
import tempfile
import unittest
from pyuqspice.ltspicer.readers import NetlistReader, CircuitReader

class NetlistReaderTests(unittest.TestCase):

    def test_reading_utf16le(self):
        netlist = NetlistReader.read("pyuqspice/test_files/Transient/netlist_creation_copy.net")
        self.assertEqual(len(netlist), 11) # Since the last line is a blank line


class CircuitReaderTests(unittest.TestCase):

    def test_reading_utf16le(self):
        circuit = CircuitReader.read("pyuqspice/test_files/Transient/netlist_creation.asc")
        self.assertEqual(len(circuit), 46)

    def test_other_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "other.asc")
            for content in (b"something else", b"", b"\xff\xfe\xff", b"\x00\xd8\x00\xd8\x00\xd8"):
                with open(path, "wb") as file:
                    file.write(content)
                with self.subTest(content), self.assertRaisesRegex(ValueError, "does not start like an LTspice schematic"):
                    CircuitReader.read(path)

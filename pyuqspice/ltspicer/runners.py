"""Interfaces to the executables of SPICE simulators.

All runners work the same way:

`result = NGSpiceRunner().run("circuit.cir")`

`df = result.read().get_pandas()`
"""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, Iterator, List, NamedTuple, Optional, Type

from .logfile import FourierAnalysisReader, MeasurementReader
from .pathfinder import LTPathFinder, find_executable
from .readers import NetlistReader, RawReader


class SimulationError(RuntimeError):
    """The simulator reported an error or did not create the raw file."""


class SimulationResult(NamedTuple):
    """Files created by a simulation. `log_path` is None if there is no log file."""
    raw_path: str
    log_path: Optional[str]

    def read(self, analysis: str | int | None = None, memmap: bool = False) -> RawReader:
        """Opens the raw file. The parameters are described in `RawReader`."""
        return RawReader(self.raw_path, analysis=analysis, memmap=memmap)

    def read_measurements(self) -> MeasurementReader:
        """Opens the log file to get the results of `.meas`."""
        return MeasurementReader(self._existing_log())

    def read_fourier(self) -> FourierAnalysisReader:
        """Opens the log file to get the results of `.four`."""
        return FourierAnalysisReader(self._existing_log())

    def _existing_log(self):
        if self.log_path is None:
            raise FileNotFoundError("The simulator did not create a log file.")
        return self.log_path


class SpiceRunner:
    """
    Common part of the runners.

    In the initialization, one can provide the path to the executable. Otherwise, it is taken from
    the environment variable given in `env_variable`, or searched for in PATH and in the usual folders.
    """

    name = ''
    env_variable = ''
    raw_extension = '.raw'

    def __init__(self, path=None) -> None:
        self._path = self._find(path)

    @classmethod
    def _find(cls, path) -> str:
        raise NotImplementedError

    def _command(self, folder: str, file: str, raw: str, log: str, ascii: bool) -> List[str]:
        """The command, to be run in the folder of the simulated file."""
        raise NotImplementedError

    @contextlib.contextmanager
    def _environment(self, folder: str, ascii: bool) -> Iterator[Optional[Dict[str, str]]]:
        """Environment variables for a simulation in `folder`, None for those of this process."""
        yield None

    def run(self, file_to_run, ascii=False, timeout=20) -> SimulationResult:
        """
        Runs the simulation and waits until it is finished.

        The raw and the log file are created next to `file_to_run` and have the same name.
        Those of a previous run are removed first.

        Parameters
        ----------
        file_to_run : str or path-like
            the netlist (LTspice also accepts a schematic, .asc)
        ascii : bool (default False)
            write the raw file as text. It is much larger and slower to read.
        timeout : float or None (default 20)
            time limit in seconds, None for no limit

        Raises
        ------
        SimulationError
            if the simulation failed
        subprocess.TimeoutExpired
            if it took longer than `timeout`
        """
        folder, file = os.path.split(os.path.abspath(file_to_run))
        if not os.path.exists(os.path.join(folder, file)):
            raise FileNotFoundError(f"The file {file_to_run} does not exist.")
        base = os.path.splitext(file)[0]
        raw, log = base + self.raw_extension, base + '.log'
        raw_path, log_path = os.path.join(folder, raw), os.path.join(folder, log)

        # Old files must not be mistaken for the result of this run
        for path in (raw_path, log_path):
            if os.path.exists(path):
                os.remove(path)
        with self._environment(folder, ascii) as env:
            process = subprocess.run(self._command(folder, file, raw, log, ascii), cwd=folder, env=env, timeout=timeout,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if process.returncode != 0:
            reason = f"finished with the error code {process.returncode}"
        elif not os.path.exists(raw_path):
            reason = f"did not create {raw}"
        else:
            return SimulationResult(raw_path, log_path if os.path.exists(log_path) else None)
        raise SimulationError(f"{self.name} {reason}.\n{self._last_messages(log_path, process.stdout)}")

    @staticmethod
    def _last_messages(log_path, output, count=20):
        if os.path.exists(log_path):
            with open(log_path, 'rb') as log:
                output += b'\n' + log.read()
        text = output.replace(b'\0', b'').decode('utf8', errors='replace')  # LTspice logs can be UTF-16
        return '\n'.join([line for line in text.splitlines() if line.strip()][-count:])


class LTSpiceRunner(SpiceRunner):
    """
    LTSpiceRunner is an interface to the executable of LTSpice.
    It can run the .asc, .net or other suitable LTSpice file. The version for macOS cannot run .asc files.

    On Linux, LTspice is run with wine.
    """

    name = 'LTspice'
    env_variable = LTPathFinder.env_variable

    def __init__(self, ltspice_path=None) -> None:
        super().__init__(ltspice_path)

    @classmethod
    def _find(cls, path):
        return LTPathFinder.find_exe_ltspice_path(path)

    def _command(self, folder, file, raw, log, ascii):
        return LTPathFinder.launch_command(self._path) + (['-ascii'] if ascii else []) + ['-b', file]


class NGSpiceRunner(SpiceRunner):
    """
    NGSpiceRunner is an interface to the executable of NGSpice.

    NGSpice does not evaluate `.meas` and `.four` when the runner asks it for a raw file. To get the results of
    `.meas`, add a `.control` section with `run` and `write <name of the netlist>.raw`, as `NGSpiceSweeper` does.

    Parameters
    ----------
    path : str (optional)
        path to the executable. On Windows use `ngspice_con.exe`, which does not open a window.
    compatibility : str (optional)
        dialect of the netlist, e.g. 'ltpsa' for LTspice and PSPICE (`ngbehavior` in the NGSpice manual)
    """

    name = 'NGSpice'
    env_variable = 'NGSPICE_PATH'

    def __init__(self, path=None, compatibility: str | None = None) -> None:
        super().__init__(path)
        self._compatibility = compatibility

    @classmethod
    def _find(cls, path):
        return find_executable(cls.name, path, cls.env_variable,
                               ('ngspice_con', 'ngspice') if sys.platform == 'win32' else ('ngspice',),
                               (r'C:\Spice64\bin\ngspice_con.exe',
                                r'C:\Program Files\Spice64\bin\ngspice_con.exe',
                                r'C:\Program Files\ngspice\bin\ngspice_con.exe',
                                '/opt/homebrew/bin/ngspice', '/usr/local/bin/ngspice'))

    def _command(self, folder, file, raw, log, ascii):
        dialect = ['-D', f'ngbehavior={self._compatibility}'] if self._compatibility else []
        # With the option -r NGSpice skips .meas, also those in a .control section
        output = [] if self._writes(os.path.join(folder, file), raw) else ['-r', raw]
        return [self._path, *dialect, '-b', *output, '-o', log, file]

    @staticmethod
    def _writes(netlist_path, raw):
        """Does the netlist write the raw file by itself, as the one of `NGSpiceSweeper`?"""
        return any(re.match(rf'\s*write\s+{re.escape(raw)}(\s|$)', line, re.IGNORECASE)
                   for line in NetlistReader.read(netlist_path))

    @contextlib.contextmanager
    def _environment(self, folder, ascii):
        # The settings delivered with NGSpice for Windows choose text files. Only the user's settings
        # file is read after them, so NGSpice gets a copy of it with one more line. (Newer versions
        # prefer a settings file next to the netlist, which then decides. Both formats can be read.)
        with tempfile.TemporaryDirectory() as settings_folder:
            with open(os.path.join(settings_folder, '.spiceinit'), 'wb') as file:
                file.write(self._user_settings(folder))
                file.write(b'\nset filetype=' + (b'ascii' if ascii else b'binary') + b'\n')
            yield {**os.environ, 'SPICE_USERINIT_DIR': settings_folder}

    @staticmethod
    def _user_settings(folder) -> bytes:
        """Contents of the user's settings file, searched for in the same order as NGSpice does."""
        variables = [os.environ.get(name) for name in ('SPICE_USERINIT_DIR', 'HOME', 'USERPROFILE')]
        for place in (variables[0], folder, *variables[1:]):
            for name in ('.spiceinit', 'spice.rc') if place else ():
                path = os.path.join(folder, place, name)
                if os.path.isfile(path):
                    with open(path, 'rb') as file:
                        return file.read()
        return b'* No settings of the user'


class XyceRunner(SpiceRunner):
    """XyceRunner is an interface to the executable of Xyce (the serial version)."""

    name = 'Xyce'
    env_variable = 'XYCE_PATH'

    @classmethod
    def _find(cls, path):
        return find_executable(cls.name, path, cls.env_variable, ('Xyce', 'xyce'),
                               (r'C:\Program Files\Xyce*\bin\Xyce.exe',
                                '/usr/local/Xyce*/bin/Xyce', '/usr/local/bin/Xyce'))

    def _command(self, folder, file, raw, log, ascii):
        return [self._path, '-l', log, '-r', raw] + (['-a'] if ascii else []) + [file]


class QSpiceRunner(SpiceRunner):
    """QSpiceRunner is an interface to the executable of QSPICE. It runs netlists (.cir), not schematics.

    There is only a Windows version. On other systems it is run with wine.
    """

    name = 'QSPICE'
    env_variable = 'QSPICE_PATH'
    raw_extension = '.qraw'

    @classmethod
    def _find(cls, path):
        folders = [r'C:\Program Files\QSPICE'] if sys.platform == 'win32' \
            else ['~/.wine/drive_c/Program Files/QSPICE']
        return find_executable(cls.name, path, cls.env_variable, ('QSPICE64',),
                               [os.path.join(folder, 'QSPICE64.exe') for folder in folders + ['~/QSPICE']])

    def _command(self, folder, file, raw, log, ascii):
        launcher = [] if sys.platform == 'win32' else ['wine']
        return launcher + [self._path] + (['-ASCII'] if ascii else []) + ['-o', log, '-r', raw, file]


RUNNERS: Dict[str, Type[SpiceRunner]] = {
    'ltspice': LTSpiceRunner,
    'ngspice': NGSpiceRunner,
    'xyce': XyceRunner,
    'qspice': QSpiceRunner,
}


def get_runner(simulator: str, path=None, **kwargs) -> SpiceRunner:
    """Returns the runner of a simulator: 'ltspice', 'ngspice', 'xyce' or 'qspice'."""
    try:
        runner = RUNNERS[simulator.lower()]
    except KeyError:
        raise ValueError(f"Unknown simulator '{simulator}'. Choose one of: {', '.join(RUNNERS)}.") from None
    return runner(path, **kwargs)

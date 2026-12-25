import sys, os
import warnings
from .pathfinder import LTPathFinder
from .readers import NetlistReader
import re 
import subprocess
from secrets import randbits
import pandas as pd
from typing import List, Set, Tuple

ENC_UTF16LE = 'utf-16 le'
ENC_UTF8 = 'utf8'


def _find_insertion_index(netlist: List[str]) -> int:
    """Index of the line before which commands can be added: .backanno (LTspice), .end or the end of the file."""
    for pattern in (r'\s*\.backanno\b', r'\s*\.end(\s|;|$)'):
        for idx, command in enumerate(netlist):
            if re.match(pattern, command, re.IGNORECASE):
                return idx
    return len(netlist)


def _parameter_statements(netlist: List[str]) -> List[List[int]]:
    """Line numbers of each `.param` statement of the main circuit, with its continuation lines."""
    statements, in_subcircuit, current = [], False, None
    for idx, line in enumerate(netlist):
        line = line.strip().lower()
        if line.startswith('+'):
            if current is not None:
                current.append(idx)
        elif line and not line.startswith('*'):  # Comments can stand between the continuation lines
            current = None
            if line.startswith('.subckt'):
                in_subcircuit = True
            elif line.startswith('.ends'):
                in_subcircuit = False
            elif re.match(r'\.params?\b', line) and not in_subcircuit:
                current = [idx]
                statements.append(current)
    return statements


def _split_assignments(netlist: List[str], statement: List[int]) -> List[Tuple[str, str]]:
    """Name (in lower case) and text of each assignment in a `.param` statement, without its comments."""
    text = " ".join(re.sub(r'^\s*(\+|\.params?\b)', '', netlist[idx], flags=re.IGNORECASE).split(';')[0].strip()
                    for idx in statement)
    # An assignment starts at `name=` or `function(arguments)=`, but not inside of brackets or quotes
    hidden, depth, quote = "", 0, None
    for character in text:
        closing = character in ')}'
        if quote:
            quote = None if character == quote else quote
            hidden += '_'
            continue
        if character in '\'"':
            quote = character
        depth -= closing
        hidden += '_' if depth > 0 or character in '\'"' else character
        depth += character in '({'
    starts = [match.start() for match in re.finditer(r'(?<![\w.$])[a-z_]\w*\s*(\(_*\))?\s*=(?!=)', hidden, re.IGNORECASE)]
    parts = [text[start:end].strip().rstrip(',') for start, end in zip(starts, starts[1:] + [None])]
    return [(re.match(r'\w+', part)[0].lower(), part) for part in parts]


def _find_block(netlist: List[str], enter_line: str, exit_line: str) -> Tuple[int, int] | None:
    """First and last line number of the first block that was added to the netlist, or None."""
    start = None
    for idx, line in enumerate(netlist):
        if line.startswith(enter_line):
            start = idx
        elif line.startswith(exit_line) and start is not None:
            return start, idx
    return None


class Sweeper:
    """Adds a sweep to a netlist for LTspice.

    LTspice needs exactly one definition of each parameter. If the netlist gives a nominal value to a parameter
    of the sweep, that line is turned into a comment. `clean` removes the sweep and brings the nominal values back.
    """

    _set_aside = "* Set aside by Sweeper: "

    def __init__(self):
        self.hash = randbits(60)
        self._default_enter_line = "* Sweep added by Sweeper"
        self._default_exit_line = "* Finished sweep by Sweeper"
        self.enter_line = f"{self._default_enter_line} {self.hash}"
        self.exit_line = f'{self._default_exit_line} {self.hash}'

    def __hash__(self):
        return self.hash

    @staticmethod
    def _sweep_lines(samples: pd.DataFrame, step_name: str) -> List[str]:
        """
        One `.step` line that counts the rows of `samples`, then one `.param` line per column.

        Each parameter is a lookup table from the step number to the value in that row.
        """
        steps = range(1, len(samples) + 1)
        lines = [f".step param {step_name} list {' '.join(map(str, steps))}"]
        for name, values in samples.items():
            points = ",".join(f"{step},{value}" for step, value in zip(steps, values))
            lines.append(f".param {name} table({step_name}, {points})")
        return lines

    def _remove_sweeps(self, netlist: List[str]) -> List[List[str]]:
        """Takes all sweeps out of the netlist, brings the nominal values back and returns the removed lines."""
        sweeps = []
        while block := _find_block(netlist, self._default_enter_line, self._default_exit_line):
            start, end = block
            sweeps.append(netlist[start + 1:end])
            del netlist[start:end + 1]
        netlist[:] = [line.removeprefix(self._set_aside) for line in netlist]
        return sweeps

    def _set_nominal_values_aside(self, netlist: List[str], names: Set[str]) -> List[str]:
        """
        Turns the definitions of the parameters `names` into comments.

        Returns `.param` lines for the other parameters that were defined in the same statements.
        """
        others = []
        for statement in _parameter_statements(netlist):
            assignments = _split_assignments(netlist, statement)
            if names.isdisjoint(name for name, _ in assignments):
                continue
            others += [f".param {text}" for name, text in assignments if name not in names]
            for idx in statement:
                netlist[idx] = self._set_aside + netlist[idx]
        return others

    def add_sweep(self, netlist_path: str, input_samples: pd.DataFrame, sweep_param_name='Rx'):
        """
        Adds a sweep to the netlist, with one step for each row of `input_samples`.

        An earlier sweep with the same `sweep_param_name` is replaced. With another name, LTspice runs
        all combinations of both sweeps.
        """
        netlist = NetlistReader.read(netlist_path)
        swept = {str(name).lower() for name in input_samples}
        sweeps = []
        for lines in self._remove_sweeps(netlist):
            first = next((i for i, line in enumerate(lines) if line.startswith('.step param ')), None)
            if first is None or lines[first].split()[2].lower() == sweep_param_name.lower():
                continue
            earlier = {line.split()[1].lower() for line in lines[first + 1:]}
            if common := swept & earlier:
                raise ValueError(f"The netlist already has another sweep of: {', '.join(sorted(common))}.")
            swept |= earlier
            sweeps.append(lines[first:])
        sweeps.append(self._sweep_lines(input_samples, sweep_param_name))
        sweeps[0] = self._set_nominal_values_aside(netlist, swept) + sweeps[0]

        idx = _find_insertion_index(netlist)
        netlist[idx:idx] = [line for sweep in sweeps for line in (self.enter_line, *sweep, self.exit_line)]
        return NetlistCreator.write_netlist_lines(netlist, netlist_path)

    def clean(self, netlist_path: str):
        """Removes the sweeps and brings the nominal values back. Returns False if there was no sweep."""
        netlist = NetlistReader.read(netlist_path)
        if not self._remove_sweeps(netlist):
            warnings.warn(f"Sweeper {self.hash}: I could not find any sweep to clean. Quitting.")
            return False
        return NetlistCreator.write_netlist_lines(netlist, netlist_path)


class NGSpiceSweeper(Sweeper):
    """Adds a sweep to a netlist for NGSpice, which does not have the `.step` command.

    The netlist is run once for each row of the samples by a `.control` section. All results are written
    to one raw file, next to the netlist and with the same name. `RawReader` returns them as steps,
    so step 1 is the first row, as in a stepped simulation of LTspice.

    If the simulation of a sample fails, the sweep stops with an error, so that the steps
    always match the rows.
    """

    def add_sweep(self, netlist_path: str, input_samples: pd.DataFrame):
        """
        Adds the sweep created from the `input_samples`, one column for each parameter.

        A parameter which is not defined in the netlist will be added to it. An earlier sweep is replaced.
        """
        base = os.path.splitext(os.path.basename(netlist_path))[0]
        if re.search(r'\s', base):
            raise ValueError("NGSpice cannot write to a file with spaces in the name. Rename the netlist.")
        netlist = NetlistReader.read(netlist_path)
        self._remove_sweeps(netlist)
        if any(re.match(r'\s*\.control\b', line, re.IGNORECASE) for line in netlist):
            raise ValueError("The netlist already has a .control section, it cannot be combined with a sweep.")

        defined = self._defined_parameters(netlist)
        lines = [f".param {name}={self._number(input_samples[name].iloc[0])}"
                 for name in input_samples if name.lower() not in defined]
        # With `appendwrite` unset the first `write` replaces the file from the previous run
        lines += [".control", "unset appendwrite"]
        for number, row in enumerate(input_samples.itertuples(index=False, name=None), start=1):
            lines += [f"alterparam {name} = {self._number(value)}" for name, value in zip(input_samples, row)]
            # The same line as in the log of LTspice, so that the results of .meas can be assigned to the samples
            lines += ["echo .step " + " ".join(f"{name}={self._number(value)}"
                                               for name, value in zip(input_samples, row)),
                      "reset",
                      "run",
                      "if $sim_status <> 0",
                      f"echo Error: the simulation of sample {number} failed",
                      "quit 1",
                      "end",
                      "foreach plot $plots",
                      "strcmp different $plot const",
                      "if $different <> 0",
                      "setplot $plot",
                      f"write {base}.raw",
                      "set appendwrite",
                      "end",
                      "end",
                      "destroy all"]
        lines += ["quit 0", ".endc"]

        idx = _find_insertion_index(netlist)
        netlist[idx:idx] = [self.enter_line, *lines, self.exit_line]
        return NetlistCreator.write_netlist_lines(netlist, netlist_path)

    @staticmethod
    def _number(value):
        return repr(float(value))

    @staticmethod
    def _defined_parameters(netlist):
        """Names of parameters defined in the main circuit, in lower case."""
        names, in_subcircuit, in_param = set(), False, False
        for line in netlist:
            line = line.strip().lower()
            if line.startswith('.subckt'):
                in_subcircuit = True
            elif line.startswith('.ends'):
                in_subcircuit = False
            if not line.startswith('+'):
                in_param = line.startswith('.param')
            if in_param and not in_subcircuit:
                names.update(re.findall(r'([a-z_]\w*)\s*=(?!=)', line))
        return names


class ConstAdd:

    def __init__(self):
        self._hash = randbits(60)
        self._default_enter_line = "* Parameters added by ConstAdd"
        self._default_exit_line = "* Finished adding by ConstAdd"
        self._enter_line = f"{self._default_enter_line} {self._hash}"
        self._exit_line = f"{self._default_exit_line} {self._hash}"

    def __hash__(self):
        return self._hash

    def add_constants(self, netlist_path: str, vars: dict):
        """
        Adds lines of type .param PARAM=VALUE to the netlist.

        Parameters
        * netlist_path : str
            path to the netlist
        * vars : dict
            a dictionary {'param_name': const_value}
        """
        # If vars is empty just quit
        if len(vars) == 0:
            return False
        # Read the netlist
        try:
            netlist = NetlistReader.read(netlist_path)
        except FileNotFoundError or UnicodeDecodeError as e:
            raise e

        idx = _find_insertion_index(netlist)
        params = [f".param {param_name}={values['Value']}" for param_name, values in vars.items()]
        netlist[idx:idx] = [self._enter_line, *params, self._exit_line]
        try:
            NetlistCreator.write_netlist_lines(netlist, netlist_path)
            return True
        except Exception as e:
            raise e

    def clean(self, netlist_path: str):
        try:
            netlist = NetlistReader.read(netlist_path)
        except UnicodeDecodeError or FileNotFoundError as e:
            raise e

        block = _find_block(netlist, self._default_enter_line, self._default_exit_line)
        if block is None:
            warnings.warn(f"ConstAdd {self._hash}: I could not find any constants to clean. Quitting.")
            return False
        start, end = block
        del netlist[start:end + 1]
        return NetlistCreator.write_netlist_lines(netlist, netlist_path)


class NetlistCreator:
    """Creates the netlist from the ASC file."""
    @staticmethod
    def create(asc_file, ltspice_path=None):
        launcher = LTPathFinder.launch_command(LTPathFinder.find_exe_ltspice_path(ltspice_path))
        timeout = 20
        pre, ext = os.path.splitext(asc_file)
        if sys.platform in ('win32', 'linux'):
            cmd = launcher + ['-netlist', asc_file]
            # Run a command to do it
            try:            
                A = subprocess.run(cmd, check=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
                assert isinstance(A, subprocess.CompletedProcess) # Assert process has completed
                assert os.path.exists(pre + '.net')  # Assert netlist exists
                return True
            except Exception as e:
                raise e
        elif sys.platform == 'darwin':
            # From scratch
            pass
        else:
            raise NotImplementedError("Other systems are not implemented")

    def _create_mac(self, asc_file):
        # TODO
        # If only the asc file is given create the netlist by scanning the contents of asc file.
        pass

    @staticmethod
    def write_netlist_lines(netlist_lines: List[str], netlist_path: str):
        # First check encoding
        if os.path.exists(netlist_path):
            encoding = NetlistReader.guess_encoding(netlist_path)
        else:
            warnings.warn("Creating new netlist")
            if sys.platform in ('win32', 'linux'):
                encoding = ENC_UTF8
            elif sys.platform == 'darwin':
                encoding = ENC_UTF16LE
            else:
                raise NotImplementedError("Platforms other than Mac, Windows and Linux (wine) are not implemented yet.")

        try:
            with open(netlist_path, 'w', encoding=encoding) as netlist:
                for line in netlist_lines:
                    print(line, file=netlist)
            return True
        except Exception as e:
            raise e





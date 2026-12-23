import sys, os
import warnings
from .pathfinder import LTPathFinder
from .readers import NetlistReader
import re 
import subprocess
from random import random
import pandas as pd
from typing import List

ENC_UTF16LE = 'utf-16 le'
ENC_UTF8 = 'utf8'


def _find_insertion_index(netlist: List[str]) -> int:
    """Index of the line before which commands can be added: .backanno (LTspice), .end or the end of the file."""
    for pattern in (r'\s*\.backanno\b', r'\s*\.end(\s|;|$)'):
        for idx, command in enumerate(netlist):
            if re.match(pattern, command, re.IGNORECASE):
                return idx
    return len(netlist)


class Sweeper:
    """Adds sweep to the LTSpice netlist."""
    def __init__(self):
        self.hash = hash(random())
        self._default_enter_line = "* Sweep added by Sweeper"
        self._default_exit_line = "* Finished sweep by Sweeper"
        self.enter_line = f"{self._default_enter_line} {self.hash}"
        self.exit_line = f'{self._default_exit_line} {self.hash}'

    def __hash__(self):
        return self.hash

    @staticmethod
    def _create_sweep_command(input_samples: pd.DataFrame, sweep_param_name):
        """
        Creates the sweep command based on the rows of the `input_samples`
        """
        nrows = len(input_samples)

        # First line .step command
        nsamples_str = " ".join([str(x + 1) for x in range(nrows)])
        param_line = f".step param {sweep_param_name} list {nsamples_str}"

        # lambda for pasting the index with the value with a comma
        values_fn = lambda inpt: ','.join(
            str(idx) + ',' + str(val)
            for idx, val in zip(range(1, nrows + 1), inpt))

        # Parameters command for the sweep
        values_lines = [
            f".param {col} table({sweep_param_name}, {values_fn(input_samples[col])})"
            for col in input_samples]

        return param_line, values_lines

    def add_sweep(self, netlist_path: str, input_samples: pd.DataFrame, sweep_param_name='Rx'):
        """
        Appends the netlist with sweep command created from the `input_samples`.
        """
        param, values = self._create_sweep_command(input_samples, sweep_param_name)
        # Read the netlist
        try:
            netlist = NetlistReader.read(netlist_path)  # Hard encoding now.
        except FileNotFoundError or UnicodeDecodeError as e:
            raise e

        idx = _find_insertion_index(netlist)
        netlist[idx:idx] = [self.enter_line, param, *values, self.exit_line]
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

        start_idx = end_idx = None
        en = enumerate(netlist)
        for idx, command in en:
            if re.match(re.escape(self._default_enter_line), command):
                start_idx = idx
            elif re.match(re.escape(self._default_exit_line), command):
                end_idx = idx
                break
            else:
                pass
        if start_idx and end_idx:
            while start_idx <= end_idx:
                netlist.pop(start_idx)
                end_idx -= 1

            try:
                NetlistCreator.write_netlist_lines(netlist, netlist_path)
                return True
            except Exception as e:
                raise e
        else:
            warnings.warn(f"Sweeper {self.hash}: I could not find any sweep to clean. Quitting.")
            return False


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

        A parameter which is not defined in the netlist will be added to it.
        """
        base = os.path.splitext(os.path.basename(netlist_path))[0]
        if re.search(r'\s', base):
            raise ValueError("NGSpice cannot write to a file with spaces in the name. Rename the netlist.")
        netlist = NetlistReader.read(netlist_path)
        if any(re.match(r'\s*\.control\b', line, re.IGNORECASE) for line in netlist):
            raise ValueError("The netlist already has a .control section, it cannot be combined with a sweep.")

        defined = self._defined_parameters(netlist)
        lines = [f".param {name}={self._number(input_samples[name].iloc[0])}"
                 for name in input_samples if name.lower() not in defined]
        # With `appendwrite` unset the first `write` replaces the file from the previous run
        lines += [".control", "unset appendwrite"]
        for number, row in enumerate(input_samples.itertuples(index=False, name=None), start=1):
            lines += [f"alterparam {name} = {self._number(value)}" for name, value in zip(input_samples, row)]
            lines += ["reset",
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
        self._hash = hash(random())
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

        start_idx = end_idx = None
        en = enumerate(netlist)
        for idx, command in en:
            if re.match(re.escape(self._default_enter_line), command):
                start_idx = idx
            elif re.match(re.escape(self._default_exit_line), command):
                end_idx = idx
                break
            else:
                pass
        if start_idx and end_idx:
            while start_idx <= end_idx:
                netlist.pop(start_idx)
                end_idx -= 1

            try:
                NetlistCreator.write_netlist_lines(netlist, netlist_path)
                return True
            except Exception as e:
                raise e
        else:
            warnings.warn(f"ConstAdd {self._hash}: I could not find any sweep to clean. Quitting.")
            return False


class NetlistCreator:
    """Creates the netlist from the ASC file."""
    @staticmethod
    def create(asc_file, ltspice_path=None):
        ltpath = LTPathFinder.find_exe_ltspice_path(ltspice_path)
        timeout = 20
        pre, ext = os.path.splitext(asc_file)
        if sys.platform in ('win32', 'linux'):
            cmd = LTPathFinder.launch_command(ltpath) + ['-netlist', asc_file]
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
            warnings.warn("Updating existing netlist.")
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
            netlist_lines = [line + '\n' for line in netlist_lines]
            for elements in range(len(netlist_lines)):
                if '�' in netlist_lines[elements]:
                    netlist_lines[elements] = netlist_lines[elements].replace('�', 'u')

            with open(netlist_path, 'w', encoding=encoding) as netlist:
                netlist.writelines(netlist_lines)
            netlist.close()
            return True
        except Exception as e:
            raise e





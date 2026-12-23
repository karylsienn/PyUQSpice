from __future__ import annotations

import argparse
import os
import re
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd

from .rawfile import ENC_UTF8, ENC_UTF16LE, analysis_from_plotname, read_plots


def complex_to_re_im(column: pd.Series) -> pd.DataFrame:
    """
    Cast complex column to its real and imaginary part.
    Example usage:

    `df = raw_reader.get_pandas()`

    `complex_to_re_im(df['V(n003)'])`

    Parameters
    ----------
    * column : pandas.Series
            the complex column to extract real and imaginary parts

    Returns
    -------
    pandas.DataFrame
        a dataframe with two columns containing real and imaginary parts

    """
    column_name = column.name
    return pd.DataFrame({
        "Re(" + column_name + ")": np.real(column),
        "Im(" + column_name + ")": np.imag(column)
    })


def complex_to_abs_rad(column: pd.Series) -> pd.DataFrame:
    column_name = column.name
    return pd.DataFrame({
        "Abs(" + column_name + ")": np.abs(column),
        "Rad(" + column_name + ")": np.angle(column, deg=False)
    })


def complex_to_log10_deg(column: pd.Series) -> pd.DataFrame:
    column_name = column.name
    return pd.DataFrame({
        "Abs(" + column_name + ")": np.log10(np.abs(column)),
        "Deg(" + column_name + ")": np.angle(column, deg=True)
    })


class InputReader:
    @staticmethod
    def read(path: str):
        pass

    @staticmethod
    def guess_encoding(path: str):
        pass


class NetlistReader(InputReader):
    """Reads the netlist file and returns its content as a list of strings"""

    @staticmethod
    def read(netlist_path: str) -> List[str]:
        # Assert the file exists.
        if os.path.exists(netlist_path):
            # Parse the file and return a list of strings
            try:
                encoding = NetlistReader.guess_encoding(netlist_path)
            except UnicodeDecodeError as e:
                raise e

            with open(netlist_path, 'r', encoding=encoding, errors='replace') as netlist:
                netlist_lines = netlist.readlines()
                netlist_lines = [line.strip("\r\n") for line in netlist_lines]
            netlist.close()
            return netlist_lines

        else:
            raise FileNotFoundError("There was a problem reading your file.")

    @staticmethod
    def guess_encoding(netlist_path: str) -> str:
        # The first line is a title and can be anything. LTspice starts it with an asterisk.
        with open(netlist_path, 'rb') as netlist:
            first_bytes = netlist.read(2)
        if first_bytes in (b'\xff\xfe', b'\xfe\xff'):  # With a byte order mark
            return 'utf-16'
        return ENC_UTF16LE if first_bytes[1:] == b'\0' else ENC_UTF8


class CircuitReader(InputReader):
    """Reads the circuit file and returns its content as a list of strings"""

    @staticmethod
    def read(circuit_path: str) -> List[str]:
        # Assert the file exists.
        if os.path.exists(circuit_path):
            # Parse the file and return a list of strings
            try:
                encoding = CircuitReader.guess_encoding(circuit_path)
            except UnicodeDecodeError as e:
                raise e

            with open(circuit_path, 'r', encoding=encoding, errors='replace') as circuit:
                circuit_lines = circuit.readlines()
                circuit_lines = [line.strip("\r\n") for line in circuit_lines]
            circuit.close()
            return circuit_lines

        else:
            raise FileNotFoundError("There was a problem reading your file.")

    @staticmethod
    def guess_encoding(circuit_path):
        with open(circuit_path, 'rb') as netlist:
            # Guess the encoding
            first_bytes = netlist.read(6)
            if first_bytes.decode(ENC_UTF16LE) == 'Ver':
                encoding = ENC_UTF16LE
            elif first_bytes.decode(ENC_UTF8) == 'Versio':
                encoding = ENC_UTF8
            else:
                raise UnicodeDecodeError(
                    f"Unknown encoding. Make sure the files are either in {ENC_UTF16LE} or {ENC_UTF8}")
        netlist.close()
        return encoding


class LTSpiceReader:
    """Base class for the output readers (raw and log files)"""
    pass


class RawReader(LTSpiceReader):
    """RawReader parses the raw file given in 'raw_path'.

    Files written by LTspice, NGSpice, Xyce and QSPICE are supported, in binary and in ASCII
    form. The simulator does not have to be specified.

    Methods returning a copy of the data, as `pandas.DataFrame` or `numpy.array`:
        * get_pandas
        * get_numpy
    Methods returning a view of the data, with the number type of the file and without another copy:
        * get_trace
        * get_x
    And information about the data:
        * get_analysis_type
        * get_steps, returning a dictionary
            {
                'step1': {'start': start_idx, 'n': length},
                ...
                'stepn': {'start': start_idx, 'n': length}
            }

    Some simulators write several analyses to one file. These are listed in `analyses`.
    Choose one with the `analysis` parameter, or with `select` if the file is already open.
    Sections with the same analysis and the same variables are treated as steps. This is how
    Xyce writes `.STEP`, and NGSpice a loop with `write` and `set appendwrite`.

    Parameters
    ----------
    raw_path : str or path-like
        the raw file
    analysis : str or int (optional)
        name of the analysis (as in `analyses`) or its position. By default the first one is taken,
        with a warning if there are more.
    memmap : bool (default False)
        map the file instead of loading it into memory. Opening is immediate and only the used
        parts of the file are loaded. Use it for large files, but only if the file is not
        overwritten (e.g. by the next simulation) as long as the reader or a trace is in use:
        the data would change or Python could crash, and Windows does not allow it at all.
        If the steps are in separate sections of the file (Xyce, or a loop in NGSpice), the
        selected analysis is still loaded into memory, to join them.
    """

    _CHUNK = 8192  # Points copied at once, small enough to stay in the processor cache

    def __init__(self, raw_path=None, analysis: str | int | None = None, memmap: bool = False) -> None:
        self.raw_path = raw_path
        self._analysis = analysis
        self._memmap = memmap
        if raw_path:
            self._parse_header()
            self._parse_rawfile()

    @property
    def analyses(self) -> List[str]:
        """Names of the analyses in the file."""
        return [group[0].analysis for group in self._groups]

    def select(self, analysis: str | int) -> RawReader:
        """Returns a reader of another analysis in the same file. The file is not read again."""
        other = RawReader()
        other.raw_path, other._memmap = self.raw_path, self._memmap
        other._groups, other._analysis = self._groups, analysis
        other._select_group()
        other._parse_rawfile()
        return other

    def get_trace(self, name: str, step: int | None = None) -> np.ndarray:
        """Returns one variable as a read-only view, without copying the data.

        The view keeps the number type of the file. Its elements are not next to each other in memory,
        so make a copy with `numpy.array` before heavy computations.

        Parameters
        ----------
        name : str
            name of the variable
        step : int (optional)
            number of the step, starting with 1. All steps by default.
        """
        (_, idx), = self._check_get_selected_columns(name)
        return self._data[self._step_slice(step), idx]

    def get_x(self, step: int | None = None) -> np.ndarray:
        """Returns the x-axis (time, frequency or the swept value) as a read-only array.

        It is a view into the file contents if these hold the axis as it is. The time of a
        transient analysis (its sign is removed) and the axis of steps stored in several
        sections are copied once, when the file is read.

        For analyses without an x-axis, such as `.op`, these are the point numbers.
        """
        return self._xvar[self._step_slice(step)]

    def _step_slice(self, step):
        if step is None:
            return slice(None)
        entry, = self._check_get_selected_steps(step).values()
        return slice(entry['start'], entry['start'] + entry['n'])

    def get_pandas(self,
                   columns: Tuple[str] | str = 'all',
                   steps: Tuple[int] | int | str = 'all',
                   interpolated: bool = False,
                   **kwargs) -> pd.DataFrame:
        """Returns a copy of the raw data as `pandas.DataFrame`.

        The first column is the x-axis: `time`, `frequency`, or the name of the swept source or
        parameter. It is left out for analyses without an x-axis, such as `.op`. Then follow
        a column `step` and the variables.

        Parameter `columns` can be either a list of column names or 'all'. Upper and lower
        case are only distinguished if there is an exact match.
        `steps` can be a list, numpy array, an integer or 'all'. In case the required steps are
        not in the data, a warning will be shown and only existing steps will be returned, or
        an empty data frame in case `steps` do not match any existing steps.

        For .tran analysis interpolation may be required. If `interpolated` is set to `True`
        the returned data frame will be interpolated for evenly-spaced points. The interpolation
        parameters can be set as keyword arguments. By default, a minimal time span across all steps
        is taken and maximum number of points is computed.
        
        Parameters
        ----------
        columns : list or str (default is "all")
            names of columns 
        steps : list | integer | str (default "all")
            steps of the analysis 
        interpolated : boolean (default False)
            whether to interpolate the data (only used when analysis is .tran)
        **kwargs
            Additional keyword arguments passed to interpolation, see below
        
        Other Parameters
        ----------------
        tmin : float
            smallest time instant (start) for performing interpolation
        tmax : float
            largest time instant (stop) for performing interpolation
        n : int
            number of evenly-spaced time instants

        Returns
        -------
        pandas.DataFrame
            a copy of the data

        Raises
        -------
        NotImplementedError
            if an interpolation is performed for data coming from not transient (.tran) analysis


        """
        # pandas stores each column contiguously, so fill the array this way from the start
        xvar, data, stepnp, colnames = self._get_data_array(
            columns, steps, interpolated, dtype=self._output_dtype(), order='F', **kwargs)
        df = pd.DataFrame(data, columns=list(colnames), copy=False)
        df.insert(0, 'step', stepnp.astype(int), allow_duplicates=True)
        if self._has_axis():
            df.insert(0, self._get_axis_label(), xvar, allow_duplicates=True)
        return df

    def get_numpy(self, columns='all', steps='all', interpolated=False, **kwargs):
        """Returns a copy of the raw data as `numpy.array`.

        The columns are the same as those of `get_pandas`: the x-axis (if the analysis has one),
        the step number and the variables. All parameters are described there.
        """
        xvar, data, stepnp, _ = self._get_data_array(columns, steps, interpolated, **kwargs)
        first = [xvar, stepnp] if self._has_axis() else [stepnp]
        result = np.empty((len(data), len(first) + data.shape[1]), dtype=self._output_dtype())
        for i, column in enumerate(first):
            result[:, i] = column
        result[:, len(first):] = data
        return result

    def get_steps(self, steps='all'):
        """Returns the dictionary
        {
            'step1': {
                'start': start_idx, 
                'n': length
            },
            'step2': {
                'start': start_idx, 
                'n': length
            },
            
            ...

            'stepn': {
                'start': start_idx,
                'n': length
            }
        }
        of steps of the original simulation.
        
        Parameters:
        ------------
        steps : list or str (default 'all')
            the steps of the simulation
        """
        return self._check_get_selected_steps(steps).copy()

    def get_analysis_type(self):
        """Returns the analysis type of this RawReader instance.

        The possible values are 'transient', 'ac', 'dc', 'op', 'noise', 'integrated noise',
        'tf', 'pz' (pole-zero), 'sens', 'disto2', 'disto3', 'sp' (S-parameters), 'fft' and
        'fra' (frequency response analysis). For anything else it is
        the plot name from the file in lower case.
        """
        return analysis_from_plotname(self.header['Plotname'])

    def _parse_header(self) -> None:
        # Sections with the same analysis and variables are steps, also when they alternate with others
        groups = {}
        for plot in read_plots(self.raw_path, self._memmap):
            groups.setdefault(plot.signature, []).append(plot)
        self._groups = list(groups.values())
        self._select_group()

    def _select_group(self):
        names = self.analyses
        analysis = self._analysis
        if analysis is None:
            if len(names) > 1:
                warnings.warn(f"There are several analyses in the file: {', '.join(names)}. Reading "
                              f"'{names[0]}'. Use the parameter `analysis` to choose another one.")
            index = 0
        elif isinstance(analysis, str):
            if analysis not in names:
                raise ValueError(f"There is no analysis '{analysis}' in the file, only: {', '.join(names)}.")
            if names.count(analysis) > 1:
                positions = [i for i, name in enumerate(names) if name == analysis]
                warnings.warn(f"There are several '{analysis}' analyses with different variables in the file. "
                              f"Reading the first one. Their positions are {positions}.")
            index = names.index(analysis)
        else:
            index = analysis
        self._plots = self._groups[index]
        self.header = dict(self._plots[0].header)
        self.header['No. Points'] = sum(len(plot.data) for plot in self._plots)

    def _parse_rawfile(self):
        plots = self._plots
        if len(plots) == 1:
            self._xvar, self._data = plots[0].x, plots[0].data
            self._step_indices = self._compute_step_indices(self._xvar)
        else:
            axes = [plot.x for plot in plots]
            self._xvar = np.concatenate(axes)
            self._data = np.concatenate([plot.data for plot in plots])
            self._step_indices, start = {}, 0
            for x in axes:
                for entry in self._compute_step_indices(x).values():
                    self._step_indices[f"step{len(self._step_indices) + 1}"] = {
                        'start': start + entry['start'], 'n': entry['n']}
                start += len(x)
        self._xvar.flags.writeable = False
        self._data.flags.writeable = False

    def _compute_step_indices(self, xvar):
        is_dc = self.header.get('Plotname') and self.get_analysis_type() == 'dc'
        if not self._has_axis():  # Every point is a complete result
            start_indices = np.arange(len(xvar))
        elif is_dc:
            # A sweep can also go downwards. A nested sweep is not marked as stepped, but it
            # always returns to its first value.
            difference = np.diff(xvar)
            direction = np.sign(difference[np.flatnonzero(difference)[:1]])
            is_start = difference * (direction[0] if len(direction) else 1) < 0
            if not self._is_stepped():
                is_start &= xvar[1:] == xvar[0]
            start_indices = np.insert(np.flatnonzero(is_start) + 1, 0, 0)
        elif self._is_stepped():
            start_indices = np.insert(np.flatnonzero(np.diff(xvar) < 0) + 1, 0, 0)
        else:
            start_indices = np.array([0])
        lengths = np.append(start_indices[1:], len(xvar)) - start_indices
        return {
            f"step{i + 1}": {'start': start, 'n': n}
            for i, (start, n) in enumerate(zip(start_indices.tolist(), lengths.tolist()))
        }

    @staticmethod
    def _steps_dict_to_numpy_array(steps_dict):
        reps = [(
            int(re.match('step([0-9]+)', k).group(1)),  # take the step number
            v['n']  # compute the number of repetitions
        ) for k, v in steps_dict.items()]
        reps = list(zip(*reps))
        return np.repeat(reps[0], reps[1])

    def _output_dtype(self):
        return np.result_type(self._data.dtype, float)

    def _get_data_array(self, columns='all', steps='all', interpolated=False, dtype=None, order='C', **kwargs):
        selection = self._check_get_selected_columns(selection=columns)
        cols, idxs = tuple(name for name, _ in selection), tuple(idx for _, idx in selection)
        dtype = dtype or self._data.dtype

        try:  # Get the steps
            step_dict = self._check_get_selected_steps(steps)
        except ValueError as e:
            warnings.warn(f"{e} Returning empty array.")
            return np.empty(0), np.empty((0, len(cols)), dtype=dtype), np.empty(0, dtype=int), cols

        if interpolated:
            return self._interpolate(cols, idxs, step_dict, dtype, order, **kwargs)

        # Copy steps which follow each other at once
        runs = []
        for entry in step_dict.values():
            start, stop = entry['start'], entry['start'] + entry['n']
            if runs and runs[-1][1] == start:
                runs[-1][1] = stop
            else:
                runs.append([start, stop])
        xvar = np.concatenate([self._xvar[start:stop] for start, stop in runs])
        data = np.empty((len(xvar), len(cols)), dtype=dtype, order=order)
        selected = slice(None) if idxs == tuple(range(self._data.shape[1])) else list(idxs)
        position = 0
        for start, stop in runs:
            for i in range(start, stop, self._CHUNK):
                part = self._data[i:min(i + self._CHUNK, stop)][:, selected]
                data[position:position + len(part)] = part
                position += len(part)
        return xvar, data, self._steps_dict_to_numpy_array(step_dict), cols

    def _interpolate(self, cols, idxs, step_dict, dtype, order, n=None, tmin=None, tmax=None):
        if self.get_analysis_type() != 'transient':
            raise NotImplementedError("Only linear interpolation provided. "
                                      "Recommended to use only with transient analysis.")
        slices = [slice(v['start'], v['start'] + v['n']) for v in step_dict.values()]
        n = max(s.stop - s.start for s in slices) if n is None else n
        tmin = max(self._xvar[s.start] for s in slices) if tmin is None else tmin
        tmax = min(self._xvar[s.stop - 1] for s in slices) if tmax is None else tmax

        tt = np.linspace(tmin, tmax, n)
        data = np.empty((len(slices) * n, len(cols)), dtype=dtype, order=order)
        for i, s in enumerate(slices):
            for j, idx in enumerate(idxs):
                data[i * n:(i + 1) * n, j] = np.interp(tt, self._xvar[s], self._data[s, idx])
        steps = self._steps_dict_to_numpy_array({k: {'n': n} for k in step_dict})
        return np.tile(tt, len(slices)), data, steps, cols

    def _check_get_selected_columns(self, selection):
        """Returns pairs (name, column in the data), in the order of the selection."""
        available = {name: i for i, name in enumerate(self._get_all_column_names())}
        if isinstance(selection, str):
            if selection.lower() == 'all':
                return list(available.items())
            selection = [selection]

        # LTspice writes V(out) and NGSpice v(out), but for SPICE these are the same.
        # The requested spelling is returned, so the same script works for both.
        ignoring_case = {}
        for name, i in available.items():
            ignoring_case.setdefault(name.lower(), i)

        selected, unknown_cols = [], []
        for name in selection:
            idx = available.get(name, ignoring_case.get(name.lower()))
            if idx is None:
                unknown_cols.append(name)
            else:
                selected.append((name, idx))

        if len(selected) == 0:  # Is there anything left?
            raise ValueError("No columns could be selected.")
        if len(unknown_cols) > 0:
            warnings.warn(f"Columns: {','.join(unknown_cols)} are not present in the data. "
                          f"Proceeding with the remaining columns.")
        return selected

    def _check_get_selected_steps(self, selection):
        if isinstance(selection, str):
            if selection.lower() == 'all':
                return self._step_indices.copy()
            raise ValueError("`selection` can be 'all', an int or a list of ints")

        unselected, selected = [], {}
        for s in np.atleast_1d(selection).tolist():
            key = f"step{int(s)}"
            if key in self._step_indices:
                selected[key] = self._step_indices[key]
            else:
                unselected.append(s)
        if len(unselected) > 0:
            warnings.warn(f"Steps: {','.join(str(u) for u in unselected)} are not present in the dataset "
                          f"and will be omitted")
        if len(selected) == 0:
            raise ValueError("There are no valid steps in the data!")
        return selected

    def _get_all_column_names(self):
        names = list(self.header['Variables'].keys())
        return names[1:] if self._has_axis() else names

    def _get_xname(self):
        return list(self.header['Variables'].keys())[0]

    def _get_axis_label(self):
        """Name of the x-axis column. The same for all simulators, e.g. `frequency` and not `FREQUENCY`."""
        name = self._get_xname()
        return name.lower() if name.lower() in ('time', 'frequency') else name

    def _get_all_steps(self):
        return list(self._step_indices.keys())

    def _has_axis(self):
        return self._plots[0].has_axis if hasattr(self, '_plots') else True

    """
    Several checks mostly going through Flags in the header.
    """

    def _is_stepped(self):
        return any(re.match('stepped', line, re.IGNORECASE) for line in self.header['Flags'])

    def _is_real(self):
        return any(re.match('real', line, re.IGNORECASE) for line in self.header['Flags'])

    def _is_complex(self):
        return any(re.match('complex', line, re.IGNORECASE) for line in self.header['Flags'])


class LogReader(LTSpiceReader):

    def __init__(self, log_path) -> None:
        self.log_path = log_path


class MeasurementReader(LogReader):

    def __init__(self, log_path) -> None:
        self.super().__init__(log_path)

    def get_pandas(self):
        pass


class FourierAnalysisReader(LogReader):

    def __init__(self, log_path) -> None:
        self.super().__init__(log_path)

    def get_pandas(self):
        pass


def parse_and_save(
        objstr: str,
        infile: str,
        outfile: str,
        **kwargs):
    """The main function. Reads the file and saves the results to a csv file."""

    if objstr == "RawReader" and re.search(r"\.q?raw$", infile):

        # Create an instance of a reader
        reader = RawReader(infile)

        # Parse the keyword arguments
        columns = kwargs.get("columns", 'all')
        steps = kwargs.get("steps", 'all')
        interpolated = kwargs.get("interpolated", False)
        rest = {k: v for k, v in kwargs.items() if k not in ('columns', 'steps', 'interpolated')}

        # Get the resulting dataframe.
        data = reader.get_pandas(columns=columns, steps=steps, interpolated=interpolated, **rest)

        # Store the dataframe in a file
        if len(outfile) == 0:
            outfile = re.sub(r"\.q?raw$", ".csv", infile)
        data.to_csv(outfile, index=False)
        print("Saved.")

    elif objstr == "MeasurementReader" and re.search(r"\.log$", infile):
        pass
    elif objstr == "FourierAnalysisReader" and re.search(r"\.log$", infile):
        pass
    else:
        raise ValueError("""Reader must be one of: RawReader, MeasurementReader, FourierAnalysisReader.
                            Make sure that the .log and .raw files match the reader.""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Read a file using the LTSpiceReader and return pandas or numpy.")
    # TODO: Maybe it will be better with subcommands?
    # subparsers = parser.add_subparsers()
    # parser_raw = subparsers.add_parser(name="raw", help="Read the raw file using RawReader")

    parser.add_argument("-r", "--reader",
                        required=True,
                        type=str,
                        choices=("RawReader", "MeasurementReader", "FourierAnalysisReader"),
                        help="""A name of the class to read the file. 
                        This should be either RawReader, MeasurementReader or FourierAnalysisReader.""")
    parser.add_argument("-f", "--file",
                        required=True,
                        type=str,
                        help="The file you want to read.")
    parser.add_argument("-o", "--outfile",
                        required=False,
                        type=str,
                        help="Output file where to store the results",
                        default="")

    # Group for numpy or pandas -- Maybe not really needed.
    # group = parser.add_mutually_exclusive_group(required=True)
    # group.add_argument("--numpy", "-np", action="store_true")
    # group.add_argument("--pandas", "-pd", action="store_true")

    # Further arguments for RawReader
    raw_group = parser.add_argument_group("Raw")
    raw_group.add_argument("--columns", "-col",
                           required=False,
                           nargs='*',
                           default='all')
    raw_group.add_argument("--steps", "-s",
                           required=False,
                           nargs="*",
                           default='all')
    raw_group.add_argument("--interpolated", "-i",
                           required=False,
                           action='store_true')
    raw_group.add_argument("--tmin",
                           required=False,
                           type=float)
    raw_group.add_argument("--tmax",
                           required=False,
                           type=float)
    raw_group.add_argument("--n",
                           required=False,
                           type=int)

    # Parse the arguments
    args = parser.parse_args()

    # Get the main arguments
    objstr = args.reader
    infile = args.file
    outfile = args.outfile
    # result = 'pandas' if args.pandas else 'numpy'
    rest = {k: v for k, v in args._get_kwargs() if k not in ('reader', 'file', 'outfile', 'numpy', 'pandas')}

    # Run the main function
    parse_and_save(
        objstr=objstr,
        infile=infile,
        outfile=outfile,
        **rest)

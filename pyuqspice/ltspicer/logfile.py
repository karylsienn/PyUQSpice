"""Readers of the results which simulators write only to the log file: `.meas` and `.four`.

Logs of LTspice and NGSpice are supported. The steps are recognised by lines such as

`.step r=1000 c=1e-09`

which LTspice writes for `.step`, and `NGSpiceSweeper` for each of its samples.
"""
from __future__ import annotations

import cmath
import math
import re
import warnings
from typing import Dict, List

import pandas as pd

from .rawfile import ENC_UTF8, ENC_UTF16LE

_SUFFIXES = {'t': 1e12, 'g': 1e9, 'meg': 1e6, 'k': 1e3, 'm': 1e-3, 'u': 1e-6, 'µ': 1e-6, 'μ': 1e-6,
             'n': 1e-9, 'p': 1e-12, 'f': 1e-15}
_NUMBER = r'[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|\.\d+(?:e[-+]?\d+)?|inf(?:inity)?|nan)'

# vmax: MAX(v(out))=0.47 FROM 0 TO 0.005    a value found in an interval
# gain: V(out) =(-3.0dB,-45°) at 1000       a value at a point
# fc: mag(V(out))=1/sqrt(2) AT 1591.5       a condition (upper case AT), here the point is the result
# ratio: vmax/vmin=1.99                     a calculated value
# tdelay=4.8e-05 FROM 0.002 TO 0.00205      TRIG and TARG, or the limits of a band
_LTSPICE_LINE = re.compile(
    r'^(?P<name>\w+)(?P<expression>:.*)?=\s*(?P<value>[^=]+?)'
    rf'(?:\s+FROM\s+(?P<from>{_NUMBER})\s+TO\s+(?P<to>{_NUMBER})|\s+(?P<word>AT|at)\s+(?P<at>{_NUMBER}))?\s*$',
    re.IGNORECASE)
_LTSPICE_FAILED = re.compile(r"^Measurement:? \"?(?P<name>\w+)\"? FAIL", re.IGNORECASE)
_LTSPICE_TABLE = re.compile(r'^Measurement:\s*(?P<name>\w+)\s*$', re.IGNORECASE)

# vmax                =  4.769877e-01 at=  1.297318e-03
# The name is filled up to 20 characters, unlike in the output of the command `print`.
_NGSPICE_LINE = re.compile(
    rf'^(?=\w+ *(?<=.{{20}})=)(?P<name>\w+) *=\s+(?P<value>failed|{_NUMBER})'
    rf'(?P<limits>(?:\s+(?:at|with|from|to|targ|trig)=\s*{_NUMBER})*)\s*$', re.IGNORECASE)
_NGSPICE_FAILED = re.compile(r'^\s*\.meas(?:ure)?\s+\w+\s+(?P<name>\w+)\b.*failed!', re.IGNORECASE)

_COMPLEX = re.compile(r'^\((?P<first>[^,]+?)(?P<db>dB)?,\s*(?P<second>[^°Â)]+)(?P<degrees>Â?°)?\)$', re.IGNORECASE)


def parse_number(text: str) -> float:
    """Converts a number, which can have a SPICE suffix, e.g. `4.7k`, `10meg` or `-1.25e-006`."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        match = re.match(rf'^({_NUMBER})(meg|[tgkmuµμnpf])[a-zΩ]*$', text, re.IGNORECASE)
        if match is None:
            raise
        return float(match.group(1)) * _SUFFIXES[match.group(2).lower()]


def parse_value(text: str) -> float | complex:
    """Converts a value of a measurement. The complex ones can have any of the three formats of LTspice:
    `(-3dB,-45°)`, `(0.7,-45°)` and `(0.5,-0.5)`. Decibels are converted to a plain magnitude.
    """
    match = _COMPLEX.match(text.strip())
    if match is None:
        return parse_number(text)
    first, second = parse_number(match.group('first')), parse_number(match.group('second'))
    if not match.group('degrees'):
        return first if second == 0 else complex(first, second)
    if match.group('db'):
        first = 10 ** (first / 20)
    # LTspice writes also the real values this way
    if second == 0:
        return first
    if abs(second) == 180:
        return -first
    return cmath.rect(first, math.radians(second))


def _read_lines(path) -> List[str]:
    with open(path, 'rb') as file:
        content = file.read()
    if content[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = content.decode('utf-16', errors='replace')
    elif content[1:2] == b'\0':
        text = content.decode(ENC_UTF16LE, errors='replace')
    else:
        try:
            text = content.decode(ENC_UTF8)
        except UnicodeDecodeError:
            text = content.decode('cp1252', errors='replace')
    return text.splitlines()


def _free_name(name, suffix, taken):
    """Returns `name`, with the suffix (and a number, if needed) if it is already `taken`."""
    candidate, number = name, 1
    while candidate in taken:
        candidate = f"{name}_{suffix}{number if number > 1 else ''}"
        number += 1
    return candidate


class LogReader:
    """Reads the steps from a log file. The results are read by the derived classes."""

    def __init__(self, log_path) -> None:
        self.log_path = log_path
        self._lines = _read_lines(log_path)
        self._steps: List[Dict[str, float | str]] = []
        # Number of the step to which each line belongs. LTspice may also list all steps at the beginning.
        self._line_steps = []
        for line in self._lines:
            parameters = self._parse_step(line)
            if parameters:
                self._steps.append(parameters)
            self._line_steps.append(max(len(self._steps), 1))

    @staticmethod
    def _parse_step(line):
        if not re.match(r'\.step\s', line, re.IGNORECASE):
            return {}
        parameters = {}
        for name, value in re.findall(r'(\S+?)=(\S+)', line):
            try:
                parameters[name] = parse_number(value)
            except ValueError:
                parameters[name] = value  # E.g. the name of a model
        return parameters

    def get_steps(self) -> pd.DataFrame:
        """Returns the values of the stepped parameters, with one row for each step.

        The steps have the same numbers as in `RawReader`. Without steps there is one row and
        only the column `step`. A parameter with the name `step` is in the column `step_param`.
        """
        steps = pd.DataFrame(self._steps or [{}])
        steps = steps.rename(columns={'step': _free_name('step', 'param', ['step', *steps.columns])})
        steps.insert(0, 'step', range(1, len(steps) + 1))
        return steps


class MeasurementReader(LogReader):
    """Reads the results of `.meas` from the log file of LTspice or NGSpice.

    NGSpice does not evaluate `.meas` when it writes the raw file in batch mode, so there are no results in the
    log of `NGSpiceRunner`, unless the netlist has a `.control` section, such as the one of `NGSpiceSweeper`.
    """

    def __init__(self, log_path) -> None:
        super().__init__(log_path)
        self._results: Dict[str, Dict[int, float | complex]] = {}  # name: {step: value}
        self._limits: Dict[str, Dict[int, float]] = {}
        self._names: List[str] = []
        self._parse()

    @property
    def names(self) -> List[str]:
        """Names of the measurements."""
        return list(self._names)

    def get_pandas(self, limits: bool = False) -> pd.DataFrame:
        """Returns the results, with one row for each step.

        The columns are `step`, the stepped parameters (if known) and the measurements. A failed
        measurement is NaN. For a condition (`WHEN`) the result is the time or frequency at which it is met.
        Complex results of `.ac` are complex numbers and not decibels. If the name of a measurement is
        already the name of another column, such as a parameter, its column is `<name>_meas`.

        Parameters
        ----------
        limits : bool (default False)
            add the columns `<name>_from` and `<name>_to`, or `<name>_at`, with the interval or the point
            of the measurement
        """
        df = self.get_steps()
        columns = []
        for name in self._names:
            columns.append((name, self._results[name]))
            if limits:
                columns += [(key, self._limits[key]) for key in (f'{name}_from', f'{name}_to', f'{name}_at')
                            if key in self._limits]
        names = {name for name, _ in columns}
        for name, values in columns:
            if name in df:  # Do not replace the other column, and leave the names of the following ones free
                name = _free_name(name, 'meas', names.union(df.columns))
            df[name] = [values.get(step, math.nan) for step in df['step']]
        return df

    def _add(self, name, step, value, **limits):
        if name not in self._results:
            self._names.append(name)
        self._results.setdefault(name, {})[step] = value
        for key, limit in limits.items():
            if limit is not None:
                self._limits.setdefault(f'{name}_{key}', {})[step] = parse_number(limit)

    def _parse(self):
        in_ngspice = False
        table = None
        for line, step in zip(self._lines, self._line_steps):
            if table:
                table = self._parse_table_row(line, *table)
                if table:
                    continue
            if re.match(r'\s*Measurements for ', line):
                in_ngspice = True
                continue
            if in_ngspice:
                self._parse_ngspice_line(line, step)
                continue

            match = _LTSPICE_TABLE.match(line)
            if match:
                self._add(match.group('name'), 0, math.nan)  # Keep the name even if there are no rows
                table = (match.group('name'), None)
                continue
            match = _LTSPICE_FAILED.match(line)
            if match:
                self._add(match.group('name'), step, math.nan)
                continue
            self._parse_ltspice_line(line)

    def _parse_ngspice_line(self, line, step):
        """Reads a result. Other lines, such as different error messages, can be between the results."""
        failed = _NGSPICE_FAILED.match(line)
        if failed:
            self._add(failed.group('name').lower(), step, math.nan)
            return
        match = _NGSPICE_LINE.match(line)
        if match:
            limits = {key.lower(): value for key, value in
                      re.findall(rf'(\w+)=\s*({_NUMBER})', match.group('limits'), re.IGNORECASE)}
            if 'trig' in limits:
                limits = {'from': limits['trig'], 'to': limits.get('targ')}
            limits.pop('with', None)
            value = match.group('value')
            self._add(match.group('name'), step, math.nan if value.lower() == 'failed' else parse_number(value),
                      **limits)

    def _parse_ltspice_line(self, line):
        match = _LTSPICE_LINE.match(line)
        if match is None or match.group('name').lower() in ('circuit', 'warning', 'error', 'note'):
            return
        if not match.group('expression') and not match.group('from'):
            return  # Other information, such as `temp=27`
        value = match.group('at') if match.group('word') == 'AT' else match.group('value')
        try:
            value = parse_value(value)
        except ValueError:
            return  # A message
        name = match.group('name')
        if self._steps:
            warnings.warn(f"The measurement '{name}' is given only once for all steps and is not read.")
            return
        self._add(name, 1, value, **{key: match.group(key) for key in ('from', 'to')},
                  at=match.group('at') if match.group('word') == 'at' else None)

    def _parse_table_row(self, line, name, header):
        """Reads a line of a table of a stepped simulation. Returns None after the last line."""
        cells = [cell.strip() for cell in line.strip().split('\t')]
        if header is None:
            return (name, cells) if cells[0].lower() == 'step' else None
        if not cells[0].isdigit():
            return None
        columns = dict(zip(header[2:], cells[2:]))
        text = columns.pop('AT') if 'AT' in columns else ''.join(cells[1:2])
        try:
            value = parse_value(text)
        except ValueError:
            if text and 'fail' not in text.lower():
                warnings.warn(f"Cannot read the result '{text}' of the measurement '{name}'.")
            value = math.nan
        limits = {key.lower(): limit for key, limit in columns.items() if key.lower() in ('from', 'to', 'at')}
        self._add(name, int(cells[0]), value, **limits)
        return name, header


class FourierAnalysisReader(LogReader):
    """Reads the results of `.four` from the log file of LTspice or NGSpice.

    NGSpice does not evaluate `.four` when it writes the raw file or runs a `.control` section. Run it
    without these (`ngspice -b -o circuit.log circuit.cir`) to get the results.
    """

    _COLUMNS = ['harmonic', 'frequency', 'magnitude', 'normalized', 'phase', 'normalized_phase']
    _SUMMARY = ['step', 'signal', 'dc', 'thd', 'thd_all']

    def __init__(self, log_path) -> None:
        super().__init__(log_path)
        self._harmonics, self._summary = [], []
        self._parse()

    def get_pandas(self) -> pd.DataFrame:
        """Returns the harmonics, with one row for each of them.

        The columns are `step`, the stepped parameters (if known), `signal`, `harmonic`, `frequency`, `magnitude`,
        `normalized` (to the first harmonic), `phase` and `normalized_phase` (both in degrees).
        """
        return self._with_parameters(pd.DataFrame(self._harmonics, columns=['step', 'signal'] + self._COLUMNS))

    def get_distortion(self) -> pd.DataFrame:
        """Returns the DC component and the total harmonic distortion in percent, one row for each signal and step.

        `thd` is calculated from the listed harmonics. `thd_all` contains all of them, only LTspice gives it.
        """
        return self._with_parameters(pd.DataFrame(self._summary, columns=self._SUMMARY))

    def _with_parameters(self, df):
        steps = self.get_steps()
        for position, name in enumerate(steps.columns[1:], start=1):
            df.insert(position, _free_name(name, 'param', [*df.columns, *steps.columns.drop(name)]),
                      df['step'].map(steps.set_index('step')[name]))
        return df

    def _parse(self):
        current = None
        for line, step in zip(self._lines, self._line_steps):
            start = re.match(r'\s*Fourier (components of|analysis for) (.+?):?\s*$', line)
            # LTspice 26 lists all steps of a signal below one title
            next_step = re.match(r'\s*step (\d+)\s*$', line, re.IGNORECASE)
            if start:
                current = self._new_summary(step, start.group(2), start.group(1) == 'analysis for')
            elif next_step and current is not None:
                if math.isnan(current['dc']):  # Nothing follows the title but the steps
                    self._summary.pop()
                current = self._new_summary(int(next_step.group(1)), current['signal'], current['ngspice'])
            elif current is not None:
                self._parse_line(line, current)

    def _new_summary(self, step, signal, ngspice):
        self._summary.append({'step': step, 'signal': signal, 'dc': math.nan, 'thd': math.nan,
                              'thd_all': math.nan, 'ngspice': ngspice})
        return self._summary[-1]

    def _parse_line(self, line, current):
        dc = re.match(rf'DC component:\s*({_NUMBER})', line, re.IGNORECASE)
        if dc:
            current['dc'] = float(dc.group(1))
            return
        thd = re.search(rf'(Partial Harmonic Distortion|Total Harmonic Distortion|THD):\s*({_NUMBER})\s*%'
                        rf'(?:\(({_NUMBER})%\))?', line, re.IGNORECASE)
        if thd:
            kind, value, all_harmonics = thd.groups()
            # Old versions of LTspice: Total ...: 0.1%(0.2%), new ones: Partial ...: 0.1%, Total ...: 0.2%
            if kind.lower().startswith('total') and not math.isnan(current['thd']):
                current['thd_all'] = float(value)
            else:
                current['thd'] = float(value)
                if all_harmonics:
                    current['thd_all'] = float(all_harmonics)
            return
        cells = line.replace('Â', '').replace('°', '').split()
        if len(cells) != len(self._COLUMNS) or not cells[0].isdigit():
            return
        try:
            numbers = [float(cell) for cell in cells[1:]]
        except ValueError:
            return
        if current['ngspice']:  # It has another order: magnitude, phase, normalized, normalized phase
            numbers[2], numbers[3] = numbers[3], numbers[2]
        if cells[0] == '0':  # NGSpice lists the DC component as a harmonic
            current['dc'] = numbers[1]
        else:
            self._harmonics.append([current['step'], current['signal'], int(cells[0]), *numbers])

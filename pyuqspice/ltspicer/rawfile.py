"""Parser for SPICE raw files (LTspice, NGSpice, Xyce and QSPICE).

All of these simulators write a variant of the Berkeley SPICE3 raw format: a text header
followed by the data, stored either point by point ("normal") or variable by variable
(LTspice "FastAccess"). A file can hold several of these header + data sections, for
instance one per analysis in NGSpice.

The simulators differ in the number type they use, and the header does not always tell which:

===========================  ==============  ===========
Section                      first variable  the others
===========================  ==============  ===========
real, LTspice                float64         float32
real, everything else        float64         float64
complex                      complex128      complex128
complex, QSPICE              float64         complex128
===========================  ==============  ===========

The parser tries the likely layout first and checks it against where the section must end
(at the end of the file or at the next header), so no simulator has to be named by the user.

Binary data is never copied here. `RawPlot.x_raw` and `RawPlot.data` are strided views
into the file contents.
"""
from __future__ import annotations

import re
import warnings
from datetime import datetime
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

ENC_UTF16LE = 'utf-16 le'
ENC_UTF8 = 'utf8'

# The order matters: "Step Analysis: ... AC Analysis" (Xyce) has to be recognised as 'ac',
# "Integrated Noise" before "Noise", "DC transfer characteristic" before "Transfer Function".
_ANALYSES = (
    (r'operating point', 'op'),
    (r'transient', 'transient'),
    (r'\bac analysis|a\.c\. small signal', 'ac'),
    (r'integrated noise', 'integrated noise'),
    (r'noise', 'noise'),
    (r'dc transfer characteristic|dc sweep', 'dc'),
    (r'transfer function', 'tf'),
    (r'pole-zero', 'pz'),
    (r'sensitivity', 'sens'),
    (r'distortion.*2nd', 'disto2'),
    (r'distortion.*3rd', 'disto3'),
    (r'distortion', 'disto'),
    (r'frequency response', 'fra'),
    (r'\bsp analysis|s-parameter', 'sp'),
    (r'spectrum|fourier|\bfft\b', 'fft'),
)

# Results that are a set of numbers and not curves, so there is no x-axis.
_NO_AXIS = ('op', 'tf', 'integrated noise', 'pz')


class RawFileError(ValueError):
    """The file is not a raw file, or it is damaged."""


def analysis_from_plotname(plotname: str) -> str:
    """Returns a short name of the analysis, or the lower-case plot name if it is not known."""
    for pattern, name in _ANALYSES:
        if re.search(pattern, plotname, re.IGNORECASE):
            return name
    return plotname.strip().lower()


class RawPlot(NamedTuple):
    """One header + data section of a raw file."""
    header: dict
    analysis: str
    has_axis: bool
    x_raw: Optional[np.ndarray]  # The first variable as stored, None if there is no x-axis
    data: np.ndarray  # The remaining variables, shape (points, variables)

    @property
    def columns(self) -> Tuple[str, ...]:
        """Names of the columns of `data`."""
        names = tuple(self.header['Variables'])
        return names[1:] if self.has_axis else names

    @property
    def x(self) -> np.ndarray:
        """The real x-axis (point numbers if there is no x-axis).

        A view of the stored values, except for transient analyses, where the time has to be
        computed.
        """
        if self.x_raw is None:
            return np.arange(len(self.data), dtype=float)
        if self.analysis == 'transient':
            # LTspice marks the points added by its compression with a negative time.
            return np.abs(self.x_raw)
        # Only the real part is meaningful. NGSpice leaves garbage in the imaginary one.
        return np.asarray(self.x_raw.real, dtype=float)

    @property
    def signature(self):
        """Sections with equal signatures are steps of the same analysis."""
        return self.analysis, tuple(self.header['Variables'])


def read_plots(path, memmap: bool = False) -> List[RawPlot]:
    """Reads all sections of a raw file.

    Parameters
    ----------
    path : str or path-like
        the raw file
    memmap : bool (default False)
        map the file instead of reading it into memory. Opening is then immediate and only
        the parts which are used are loaded, but the file must not change while the
        result is in use.
    """
    if memmap:
        buffer = np.asarray(np.memmap(path, dtype=np.uint8, mode='r'))
    else:
        buffer = np.fromfile(path, dtype=np.uint8)
        buffer.flags.writeable = False

    encoding = _guess_encoding(buffer, path)
    plots, position = [], 0
    while position is not None:
        plot, position = _read_plot(buffer, position, encoding, plots[0].header if plots else {})
        plots.append(plot)
    return plots


def _guess_encoding(buffer, path):
    start = buffer[:12].tobytes()
    for encoding in (ENC_UTF8, ENC_UTF16LE):
        if start.startswith('Title'.encode(encoding)):
            return encoding
    raise RawFileError(f"{path} is not a SPICE raw file, or its encoding is not known.")


def _read_plot(buffer, start, encoding, first_header):
    """Returns the section starting at `start` and the position of the next one (or None)."""
    def enc(text):
        return re.escape(text.encode(encoding))

    marker = re.compile(b'(?<=' + enc('\n') + b')(' + enc('Binary') + b'|' + enc('Values') + b')'
                        + enc(':') + b'(?:' + enc('\r') + b')?' + enc('\n'))
    found = marker.search(buffer, start)
    if found is None:
        raise RawFileError("The raw file has a header but no data.")
    text = _decode(buffer[start:found.start()].tobytes(), encoding)
    header = _parse_header(text)
    for key in ('Title', 'Date'):  # Xyce writes these only once per file
        if key not in header and key in first_header:
            header[key] = first_header[key]
    header['Binary_offset'] = found.end()
    header['Encoding'] = encoding

    if _decode(found.group(1), encoding) == 'Binary':
        x, data, end = _read_binary(buffer, found.end(), header, encoding)
    else:
        x, data, end = _read_ascii(buffer, found.end(), header, encoding)
    header['No. Points'] = len(x)

    analysis = analysis_from_plotname(header['Plotname'])
    has_axis = _has_axis(analysis, header)
    if not has_axis:
        # Put the first variable next to the others. This is the only copy, of a few numbers.
        data = np.column_stack((x, data))
        x = None
    return RawPlot(header, analysis, has_axis, x, data), _next_header(buffer, end, encoding)


def _decode(raw, encoding):
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError:  # Windows simulators put e.g. a path or a unit in the ANSI code page
        return raw.decode('latin-1' if encoding == ENC_UTF8 else encoding, errors='replace')


def _parse_header(text):
    header = {'Flags': [], 'Plotname': ''}
    lines = iter(text.replace('\r\n', '\n').replace('\r', '\n').split('\n'))
    for line in lines:
        if line.startswith('.'):  # QSPICE lists .param and .alias lines in the header
            header.setdefault('Directives', []).append(line)
            continue
        key, colon, value = line.partition(':')
        key, value = key.strip(), value.strip()
        if not colon:
            continue
        if key == 'Variables':
            break
        if key == 'Flags':
            value = value.split()
        elif key == 'No. Variables':
            value = int(value)
        elif key == 'No. Points':  # Left empty when Xyce is interrupted
            value = int(value) if value else None
        elif key == 'Offset':
            value = float(value)
        elif key == 'Date':
            try:
                value = datetime.strptime(value, "%a %b %d %H:%M:%S %Y")
            except ValueError:
                pass  # Not every simulator uses this format, keep the text
        header[key] = value
    if 'No. Variables' not in header or 'No. Points' not in header:
        raise RawFileError("The header does not give the number of variables and points.")

    variables = {}
    for index in range(header['No. Variables']):
        line = next(lines, '').strip()
        # Names can hold spaces, so use the tabs if there are any
        parts = line.split('\t') if '\t' in line else line.split()
        if len(parts) < 2:
            raise RawFileError("The header does not list all variables.")
        name = parts[1]
        if name in variables:  # Keep both, instead of silently dropping the first one
            name = f"{name}#{index}"
        variables[name] = {'Index': index, 'Description': parts[2] if len(parts) > 2 else ''}
    if not variables:
        raise RawFileError("There are no variables in the raw file.")
    header['Variables'] = variables
    return header


def _has_axis(analysis, header):
    name, properties = next(iter(header['Variables'].items()))
    if properties['Description'].lower() in ('time', 'frequency') or name.lower() in ('time', 'frequency'):
        return True
    if analysis in _NO_AXIS:
        return False
    return analysis != 'sens'  # A DC sensitivity is a set of numbers, an AC one has a frequency


def _is_complex(header):
    flags = [flag.lower() for flag in header['Flags']]
    if 'complex' in flags:
        return True
    if 'real' in flags:
        return False
    raise RawFileError("Unknown flags! Don't know how to read the raw file.")


def _layouts(header):
    """Possible (first variable, other variables) number types, the most likely one first."""
    if _is_complex(header):
        layouts = [('<c16', '<c16'), ('<f8', '<c16')]
        qspice = 'qspice' in str(header.get('Command', '')).lower()
        return layouts[::-1] if qspice else layouts
    layouts = [('<f8', '<f8'), ('<f8', '<f4')]
    ltspice = 'ltspice' in str(header.get('Command', '')).lower()
    double = any(flag.lower() == 'double' for flag in header['Flags'])
    return layouts[::-1] if ltspice and not double else layouts


def _read_binary(buffer, start, header, encoding):
    nvars, npoints = header['No. Variables'], header['No. Points']
    available = len(buffer) - start
    layouts = _layouts(header)

    def size_of(layout):
        return np.dtype(layout[0]).itemsize + (nvars - 1) * np.dtype(layout[1]).itemsize

    layout = layouts[0]
    if npoints is not None:
        for candidate in layouts:
            if _is_section_end(buffer, start + npoints * size_of(candidate), encoding):
                layout = candidate
                break
    rowsize = size_of(layout)
    if npoints is None or npoints * rowsize > available:
        complete = available // rowsize
        warnings.warn(f"The raw file is incomplete, the simulation was probably interrupted. "
                      f"Reading {complete} of {npoints or 'an unknown number of'} points.")
        if _is_fast_access(header):
            raise RawFileError("An incomplete FastAccess file cannot be read.")
        npoints = complete

    xsize, size = (np.dtype(t).itemsize for t in layout)
    if _is_fast_access(header):
        xstride, strides, first = xsize, (size, npoints * size), start + npoints * xsize
    else:
        xstride, strides, first = rowsize, (rowsize, size), start + xsize

    # These are the strided views. Unlike `as_strided`, `ndarray` checks that they are within the buffer.
    if npoints == 0 or nvars == 1:
        data = np.empty((npoints, nvars - 1), dtype=layout[1])
    else:
        data = np.ndarray((npoints, nvars - 1), layout[1], buffer, first, strides)
    x = np.ndarray((npoints,), layout[0], buffer, start, (xstride,)) if npoints else np.empty(0, layout[0])
    return x, data, start + npoints * rowsize


def _is_fast_access(header):
    return any(flag.lower() == 'fastaccess' for flag in header['Flags'])


def _is_section_end(buffer, position, encoding):
    if position > len(buffer):
        return False
    if _next_header(buffer, position, encoding) is not None:
        return True
    # At most a few line ends can follow. Zeros are not skipped, they can be a part of the data.
    rest = buffer[position:position + 64].tobytes()
    return len(rest) < 64 and not rest.decode(encoding, errors='replace').strip('\r\n')


def _next_header(buffer, position, encoding):
    """Position of the header which starts at `position`, not counting blank lines, or None."""
    chunk = buffer[position:position + 64].tobytes()
    skipped = 0
    newlines = [character.encode(encoding) for character in '\r\n']
    width = len(newlines[0])
    while chunk[skipped:skipped + width] in newlines:
        skipped += width
    if chunk[skipped:].startswith(('Title:'.encode(encoding), 'Plotname:'.encode(encoding))):
        return position + skipped
    return None


def _read_ascii(buffer, start, header, encoding):
    nvars, npoints = header['No. Variables'], header['No. Points']
    following = re.compile(re.escape('\n'.encode(encoding)) + b'(?='
                           + re.escape('Title:'.encode(encoding)) + b'|'
                           + re.escape('Plotname:'.encode(encoding)) + b')').search(buffer, start)
    end = following.end() if following else len(buffer)
    text = _decode(buffer[start:end].tobytes(), encoding)

    # A point is: number, first variable, other variables. Complex numbers are "re,im".
    is_complex = _is_complex(header)
    complex_x = is_complex and ',' in text.lstrip().partition('\n')[0]
    per_point = 1 + (2 if complex_x else 1) + (nvars - 1) * (2 if is_complex else 1)
    # Convert only what is needed, Xyce may write a message after the data
    wanted = -1 if npoints is None else npoints * per_point
    numbers = _parse_numbers(text.replace(',', ' '), wanted)
    if len(numbers) < wanted or npoints is None:
        npoints = len(numbers) // per_point
        warnings.warn(f"The raw file is incomplete, the simulation was probably interrupted. "
                      f"Reading {npoints} points.")
    table = numbers[:npoints * per_point].reshape(npoints, per_point)
    first = 3 if complex_x else 2
    data = table[:, first:]
    if is_complex:
        data = data[:, ::2] + 1j * data[:, 1::2]
    x = table[:, 1] + 1j * table[:, 2] if complex_x else table[:, 1]
    return x, data, end


def _parse_numbers(text, count):
    """Converts `count` numbers (all if it is -1), or fewer if there is something else before the end."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        try:
            return np.fromstring(text, dtype=float, sep=' ', count=count)
        except (ValueError, DeprecationWarning):  # Depends on the version of NumPy
            pass
    numbers = []
    for word in text.split():
        try:
            numbers.append(float(word))
        except ValueError:
            break
    return np.array(numbers)

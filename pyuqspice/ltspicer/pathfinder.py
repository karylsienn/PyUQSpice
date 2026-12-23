import glob
import os
import shutil
import sys


def find_executable(name, path=None, env_variable=None, commands=(), candidates=()):
    """
    Finds the executable of a simulator.

    Parameters
    * name : str
        name of the simulator, for the error message
    * path : str
        path given by the user. If it is there, nothing else is checked.
    * env_variable : str
        environment variable with the path
    * commands : tuple
        commands to look for in PATH
    * candidates : tuple
        usual locations, may contain `~` and wildcards
    """
    path = path or (env_variable and os.environ.get(env_variable))
    if path:
        path = os.path.expanduser(path)
        # A command, such as `ngspice`, is fine as well
        found = path if _is_usable(path) else shutil.which(path)
        if found:
            return os.path.abspath(found)
        raise FileNotFoundError(f"The executable path: {path} could not be found or I cannot access it.")

    for command in commands:
        found = shutil.which(command)
        if found:
            return os.path.abspath(found)  # The simulator is started from another folder
    for candidate in candidates:
        # In case of several versions take the last one
        for found in sorted(glob.glob(os.path.expanduser(candidate)), reverse=True):
            if _is_usable(found):
                return found
    hint = f" or set the environment variable {env_variable}" if env_variable else ""
    raise FileNotFoundError(f"{name} could not be found. Provide the path to the executable{hint}.")


def _is_usable(path):
    """Can the file be started? Wine only has to read a Windows program."""
    by_wine = sys.platform != 'win32' and path.lower().endswith('.exe')
    return os.path.isfile(path) and os.access(path, os.R_OK if by_wine else os.X_OK)


class LTPathFinder:
    """Finds and returns LTSpice path if not provided by the user."""

    env_variable = 'LTSPICE_PATH'

    not_implemented_string = "Platforms other than Mac, Windows and Linux (wine) are not implemented yet"

    @staticmethod
    def find_exe_ltspice_path(ltspice_path=None):
        if sys.platform == 'darwin':
            candidates = ["/Applications/LTspice.app/Contents/MacOS/LTspice",
                          "/Applications/LTspice*.app/Contents/MacOS/LTspice"]
        elif sys.platform == 'win32':
            candidates = [
                "C:\\Program Files\\ADI\\LTspice\\LTspice.exe",
                os.path.join("~", "AppData", "Local", "Programs", "ADI", "LTspice", "LTspice.exe"),
                "C:\\Program Files\\LTC\\LTspiceXVII\\XVIIx64.exe",
            ]
        elif sys.platform == 'linux':
            drive = "~/.wine/drive_c"
            candidates = [
                f"{drive}/Program Files/ADI/LTspice/LTspice.exe",
                f"{drive}/users/*/AppData/Local/Programs/ADI/LTspice/LTspice.exe",
                f"{drive}/Program Files/LTC/LTspiceXVII/XVIIx64.exe",
            ]
        else:
            raise NotImplementedError(LTPathFinder.not_implemented_string)
        return find_executable("LTspice", ltspice_path, LTPathFinder.env_variable, candidates=candidates)

    @staticmethod
    def launch_command(ltspice_path):
        """
        Beginning of the command that starts LTspice, as a list. On Linux it needs wine.

        Newer versions for macOS are the Windows program with an own copy of wine. The program in
        `Contents/MacOS` then ignores the netlist and reports success, so wine is started directly.
        """
        if sys.platform == 'darwin':
            contents = os.path.dirname(os.path.dirname(os.path.realpath(ltspice_path)))
            wine = os.path.join(contents, 'SharedSupport', 'ltspice', 'bin', 'wine')
            if os.path.exists(wine):
                return [wine, '--bottle', 'ltspice', '--wait-children',
                        'C:\\Program Files\\ADI\\LTspice\\LTspice.exe']
        if sys.platform == 'linux' and ltspice_path.lower().endswith('.exe'):
            return ['wine', ltspice_path]
        return [ltspice_path]

    @staticmethod
    def find_sym_folder(sym_folder=None):
        if sym_folder:
            _sym_folder = sym_folder
        else:
            if sys.platform == 'darwin':
                _sym_folder = os.path.join(os.path.expanduser('~'),
                                           "Library", "Application Support", "LTspice", "lib", "sym")
            elif sys.platform == 'win32':
                candidates = [
                    "C:\\Program Files\\ADI\\LTspice\\lib\\sym",
                    os.path.join(os.path.expanduser('~'), "AppData", "Local", "LTspice", "lib", "sym"),
                    "C:\\Program Files\\LTC\\LTspiceXVII\\lib\\sym",
                ]
                _sym_folder = next((c for c in candidates if os.path.isdir(c)), candidates[0])
            elif sys.platform == 'linux':
                _sym_folder = os.path.join(os.path.expanduser('~'), 'Documents', 'LTspiceXVII', 'lib', 'sym')
            else:
                _sym_folder = None
                raise NotImplementedError(LTPathFinder.not_implemented_string)

        if os.path.exists(_sym_folder) and os.path.isdir(_sym_folder):
            return _sym_folder
        else:
            raise FileNotFoundError(f"Folder {_sym_folder} is no a valid symbols folder.")

    @staticmethod
    def find_cmd_sep():
        if sys.platform == 'darwin':
            return '; '
        elif sys.platform == 'win32':
            return ' && '
        elif sys.platform == 'linux':
            return '; '
        else:
            raise NotImplementedError(LTPathFinder.not_implemented_string)

"""Start any module of the project, from any folder:

    python -I run.py experiments.run_experiments --groups main --workers 3

Isolated mode (-I) stops Python from importing code out of the current folder, which
matters because the data folders hold files from the internet.
"""
import ctypes
import os
import runpy
import sys
from pathlib import Path


def ask_for_full_speed() -> None:
    """Windows slows down programs without a window, which made training about four times slower here.

    The request is valid for this process only and changes no setting of the computer.
    """
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # version, "about the execution speed", "do not throttle"
        kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, state, ctypes.sizeof(state))  # 4: power throttling


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ask_for_full_speed()
    # NumPy and SciPy would otherwise reserve about 1.2 GB per process on a CPU with 20 threads.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    del sys.argv[0]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
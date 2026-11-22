"""Resume the local search once its attached Windows worker exits."""
import argparse
import ctypes
from ctypes import wintypes
import json
import subprocess
import sys

from .hb_preprocessing_adaptive import RUN


def wait_for_worker(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            return
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        while not (RUN/"stop.request").exists():
            status = kernel.WaitForSingleObject(handle, 30000)
            if status == 0:
                return
            if status != 258:
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--after-pid", type=int, required=True)
    args = parser.parse_args()
    wait_for_worker(args.after_pid)
    if (RUN/"stop.request").exists():
        return
    progress = RUN/"progress.json"
    if progress.exists() and json.loads(progress.read_bytes()).get("goal_reached"):
        if (RUN/"goal_test.json").exists():
            return
    subprocess.run([sys.executable, "-u", "-m", "tseries.hb_preprocessing_adaptive"],
                   check=True)


if __name__ == "__main__":
    main()

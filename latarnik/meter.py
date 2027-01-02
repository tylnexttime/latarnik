"""What one batch of words cost a machine: time, bytes from the disk, memory that is left. Without this we would tune blind.

Two numbers for the disk, because neither is enough. Windows counts for a process only what it asked for with `read`: llama.cpp's
direct reader does. What comes in by page faults, because a file is mapped, shows only in the counter of the whole drive, and there
other programs count too. Linux counts both kinds for the process, so there the two numbers are the same.
"""
import ctypes as C
import csv
import os
import time
from typing import NamedTuple

from .measure import ram_mib


class Cost(NamedTuple):
    ms: float           # of computing
    read: int           # bytes that this process read
    drive: int          # bytes that came from the drives with the model's files, for any program
    ram: int            # MiB free
    card: int           # MiB free on the first graphics card


def _numbers(lines):
    """{name: number} from lines like `read_bytes: 4096`, as Linux writes them."""
    return {line.split(":")[0]: int(line.split()[1]) for line in lines if len(line.split()) > 1}


if os.name == "nt":
    _k = C.WinDLL("kernel32", use_last_error=True)
    _k.GetCurrentProcess.restype = _k.CreateFileW.restype = C.c_void_p
    _k.CreateFileW.argtypes = [C.c_wchar_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p]
    _k.DeviceIoControl.argtypes = [C.c_void_p, C.c_uint32, C.c_void_p, C.c_uint32, C.c_void_p, C.c_uint32, C.POINTER(C.c_uint32), C.c_void_p]
    _k.GetProcessIoCounters.argtypes = [C.c_void_p, C.c_void_p]

    def _process():
        six = (C.c_uint64 * 6)()
        _k.GetProcessIoCounters(_k.GetCurrentProcess(), six)
        return six[3]

    def _open(path):
        drive = os.path.splitdrive(os.path.abspath(path))[0]
        handle = _k.CreateFileW("\\\\.\\" + drive, 0, 3, None, 3, 0, None) if drive.endswith(":") else None   # no rights asked for, none needed
        return drive, (None if handle == C.c_void_p(-1).value else handle)

    def _drive(handle):
        out, n = (C.c_uint64 * 32)(), C.c_uint32()
        return out[0] if _k.DeviceIoControl(handle, 0x70020, None, 0, out, C.sizeof(out), C.byref(n), None) else 0   # IOCTL_DISK_PERFORMANCE
else:
    def _process():
        with open("/proc/self/io") as f:
            return _numbers(f)["read_bytes"]

    def _open(path):
        return "", None


class Meter:
    """Ask it after every batch. It says what was read since the last time."""

    def __init__(self, library, files):
        self.drives = [handle for handle in dict(_open(path) for path in files).values() if handle]
        self.library, self.before = library, self._read()

    def _read(self):
        read = _process()
        return read, sum(_drive(handle) for handle in self.drives) if self.drives else read

    def cost(self, seconds):
        now, cards = self._read(), self.library.find_cards()
        (read, drive), self.before = (b - a for a, b in zip(self.before, now)), now
        return Cost(seconds * 1e3, read, drive, ram_mib(), cards[0][1] if cards else 0)


class Lines:
    """One line per batch and machine, in a file that any spreadsheet opens. Every line is written at once: a lost evening teaches this."""

    HEAD = ["clock", "text", "position", "words", "machine", "blocks", "total_ms", "compute_ms", "read_mb", "drive_mb", "free_ram_mib", "free_card_mib"]

    def __init__(self, path):
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.file = open(path, "a", newline="", encoding="utf-8", buffering=1)
        self.out = csv.writer(self.file)
        if new:
            self.out.writerow(self.HEAD)

    def add(self, text, position, words, machine, blocks, total, cost):
        self.out.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), text, position, words, machine, blocks, f"{total:.1f}", f"{cost.ms:.1f}", f"{cost.read / 1e6:.2f}",
                           f"{cost.drive / 1e6:.2f}", cost.ram, cost.card])

    def close(self):
        self.file.close()

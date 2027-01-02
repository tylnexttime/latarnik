"""Latarnik: one language model over several machines on an ordinary network."""
import glob
import hashlib
import os

__version__ = "0.3.0"


def code():
    """A short hash of the program itself. Somebody who copies the folder to three machines all day forgets one of them, and the version does not tell."""
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.abspath(__file__))), "*.py"))):
        with open(path, "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))   # git may give Windows other line ends
    return h.hexdigest()[:8]

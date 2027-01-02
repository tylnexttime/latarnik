"""Makes a few files of random bytes, for those who have no large model at hand.

    python make_files.py FOLDER                        3 files of 1,024 MiB in a NEW folder: 3.2 GB
    python make_files.py FOLDER --files 2 --mib 512    then give the other programs --least 512

Delete the folder afterwards. Random bytes, because a drive may store zeros without storing them. Files written a moment ago often lie in the quick
part of an SSD, so they can be faster than a model that has been there for weeks: compare the lines of one run, and not two drives by this.
"""
import argparse
import os
import shutil
import sys
import time

MIB = 1 << 20


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("folder", help="a folder that does not exist yet")
    q.add_argument("--files", type=int, default=3, metavar="N")
    q.add_argument("--mib", type=int, default=1024, metavar="MIB", help="size of each file (1024)")
    a = q.parse_args()
    if a.files < 1 or a.mib < 16:
        q.error("at least one file, and at least 16 MiB in each")
    if os.path.exists(a.folder):
        sys.exit(f"{a.folder} exists already. This program writes only into a folder that it makes itself")
    above = os.path.dirname(os.path.abspath(a.folder))
    if not os.path.isdir(above):
        sys.exit(f"{above} does not exist")
    if shutil.disk_usage(above).free < a.files * a.mib * MIB + 5 * (1 << 30):
        sys.exit("too little room: 5 GiB should stay free on the drive")
    os.mkdir(a.folder)
    for n in range(a.files):
        with open(os.path.join(a.folder, f"random-{n + 1}.bin"), "xb") as f:
            for done in range(0, a.mib, 16):
                f.write(os.urandom(min(16, a.mib - done) * MIB))
            f.flush()
            os.fsync(f.fileno())
    time.sleep(5)   # Windows goes on holding what was written a moment ago, and that alone slows the first measurement
    print(f"{a.files} files of {a.mib} MiB in {a.folder}. Delete the folder when you are done")


if __name__ == "__main__":
    main()

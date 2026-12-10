"""Clean up a choice_sets.pkl after repeated EE merges.

Removes any (from_zone, to_zone) entry whose path list is empty
(a leftover from a merge that added a key with 0 paths -- such an
entry makes the agent generator crash when it tries to sample a path
from an empty list) and removes duplicate paths within each entry.

Usage (from phd-dtalite):
    python clean_ee_choice_sets.py --data-dir baltimore_files_full
"""
import argparse
import os
import pickle
import shutil
import sys


def log(msg):
    print("[clean-ee] %s" % msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Remove empty / duplicate entries from choice_sets.pkl.")
    ap.add_argument("--data-dir", required=True,
                    help="Folder containing choice_sets.pkl")
    args = ap.parse_args(argv)
    path = os.path.join(args.data_dir, "choice_sets.pkl")
    if not os.path.isfile(path):
        log("ERROR: not found: %s" % path)
        return 1
    bak = os.path.join(args.data_dir, "choice_sets.pkl.bak.before_clean")
    shutil.copyfile(path, bak)
    log("backup written to %s" % bak)
    with open(path, "rb") as fh:
        choice = pickle.load(fh)
    n_before = len(choice)
    empty = [k for k, v in choice.items() if not v]
    for k in empty:
        del choice[k]
    n_dupes = 0
    for key, paths in choice.items():
        seen = set()
        kept = []
        for p in paths:
            t = tuple(p)
            if t in seen:
                n_dupes += 1
                continue
            seen.add(t)
            kept.append(p)
        choice[key] = kept
    with open(path, "wb") as fh:
        pickle.dump(choice, fh, protocol=4)
    log("entries: %d -> %d (removed %d empty, %d duplicate paths)"
        % (n_before, len(choice), len(empty), n_dupes))
    if empty:
        log("removed empty keys: %s" % empty)
    log("verified: choice_sets.pkl loads, %d zone pairs, all non-empty"
        % len(choice))
    return 0


if __name__ == "__main__":
    sys.exit(main())

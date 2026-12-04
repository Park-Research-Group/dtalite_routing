#!/usr/bin/env python3
"""Collect the most recent wholerunner v2 run into a SLIM zip for figures.

Same run detection as collect_latest_run.py (per-seed results dirs
sharing a <results-dir> prefix, plus <results-dir>_multiseed/), but
only the files the figures actually need:

  - summary.csv / summary.txt (per-seed + aggregate)
  - manifest.txt (run provenance)
  - *_summary.txt (per-test / per-level summaries)
  - *LinkMOE.csv (predicted + actual link volumes, per test / level /
    method)
  - *_vc.csv (per-link V/C tables, when present on disk)
  - mpr_table*.csv (MPR sweep tables)

Everything else is left out, in particular:
  - *LinkTDMOE.csv (per-link time-dependent output -- the bulk of the
    full collector's zip, ~200 KB each, ~200 per seed)
  - *agent.csv (per-agent files, large)
  - *_routes.csv (route files, large)

The full collector (collect_latest_run.py) walks the whole results
tree and takes every .csv/.txt except agent files, which is why its
zip came out around 400 MB. This one takes only the allowlist above,
which should land around 10-20 MB for a 10-seed run.

Usage (run from the directory holding the results folders):
    python collect_slim.py
    python collect_slim.py --results-root C:\\path\\to\\results_parent
    python collect_slim.py --list-runs
    python collect_slim.py --zip-name my_run_slim.zip

The zip is named <base>_slim_<YYYYMMDD-HHMM>.zip by default, with the
timestamp taken from the run's newest file (local time), and written
next to the results folders unless --out-dir is given. Read-only on
the results folders: the zip is the only thing written.
"""

import argparse
import os
import re
import sys
import time
import zipfile

SEED_RE = re.compile(r"^(.*)_seed(\d+)$")
AGG_RE = re.compile(r"^(.*)_multiseed$")


def dir_mtime(path):
    latest = 0.0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            try:
                m = os.path.getmtime(os.path.join(dirpath, name))
            except OSError:
                continue
            if m > latest:
                latest = m
    return latest


def find_runs(root):
    runs = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        m = SEED_RE.match(name)
        if m:
            base = m.group(1)
            run = runs.setdefault(base, {"base": base, "seed_dirs": [],
                                         "agg_dir": None})
            run["seed_dirs"].append(path)
            continue
        m = AGG_RE.match(name)
        if m:
            base = m.group(1)
            run = runs.setdefault(base, {"base": base, "seed_dirs": [],
                                         "agg_dir": None})
            run["agg_dir"] = path
            continue
        if os.path.isfile(os.path.join(path, "summary.csv")):
            runs.setdefault(name, {"base": name, "seed_dirs": [path],
                                   "agg_dir": None})
    out = []
    for run in runs.values():
        dirs = list(run["seed_dirs"])
        if run["agg_dir"]:
            dirs.append(run["agg_dir"])
        run["mtime"] = max((dir_mtime(d) for d in dirs), default=0.0)
        run["seed_dirs"].sort()
        out.append(run)
    out.sort(key=lambda r: (r["mtime"], r["base"]), reverse=True)
    return out


def keep(name):
    low = name.lower()
    if low == "summary.csv" or low == "summary.txt":
        return True
    if low == "manifest.txt":
        return True
    if low.endswith("_summary.txt"):
        return True
    if low.endswith("linkmoe.csv"):
        return True
    if low.endswith("_vc.csv"):
        return True
    if low.startswith("mpr_table") and low.endswith(".csv"):
        return True
    return False


def collect(run, out_dir, zip_name=None):
    stamp = time.strftime("%Y%m%d-%H%M", time.localtime(run["mtime"]))
    if zip_name is None:
        zip_name = "%s_slim_%s.zip" % (run["base"], stamp)
    zip_path = os.path.join(out_dir, zip_name)
    added = []
    total = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        dirs = [(d, os.path.basename(d)) for d in run["seed_dirs"]]
        if run["agg_dir"]:
            dirs.append((run["agg_dir"], os.path.basename(run["agg_dir"])))
        for seed_dir, arc_prefix in dirs:
            for dirpath, _dirnames, filenames in os.walk(seed_dir):
                rel_dir = os.path.relpath(dirpath, seed_dir)
                arc_dir = arc_prefix if rel_dir == "." else \
                    arc_prefix + "/" + rel_dir.replace(os.sep, "/")
                for name in sorted(filenames):
                    if not keep(name):
                        continue
                    src = os.path.join(dirpath, name)
                    arc = arc_dir + "/" + name
                    z.write(src, arc)
                    added.append(arc)
                    total += os.path.getsize(src)
    return zip_path, added, total


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Slim-collect the most recent wholerunner v2 run.")
    ap.add_argument("--results-root", default=".",
                    help="directory holding the results folders "
                         "(default: current dir)")
    ap.add_argument("--out-dir", default=None,
                    help="where to write the zip (default: next to the "
                         "results folders)")
    ap.add_argument("--zip-name", default=None,
                    help="zip filename (default: "
                         "<base>_slim_<YYYYMMDD-HHMM>.zip)")
    ap.add_argument("--list-runs", action="store_true",
                    help="list detected runs and exit")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.results_root)
    runs = find_runs(root)
    if not runs:
        print("No runs found under %s" % root, file=sys.stderr)
        return 1
    if args.list_runs:
        for r in runs:
            print("%s  seeds=%d  agg=%s  mtime=%s" % (
                r["base"], len(r["seed_dirs"]), bool(r["agg_dir"]),
                time.strftime("%Y-%m-%d %H:%M", time.localtime(r["mtime"]))))
        return 0
    run = runs[0]
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else root
    zip_path, added, total = collect(run, out_dir, args.zip_name)
    print("run: %s (%d seed dir(s)%s)" % (
        run["base"], len(run["seed_dirs"]),
        ", + aggregate" if run["agg_dir"] else ""))
    print("wrote %s" % zip_path)
    print("%d files, %.1f MB uncompressed" % (len(added), total / 1e6))
    print("zip size: %.1f MB" % (os.path.getsize(zip_path) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())

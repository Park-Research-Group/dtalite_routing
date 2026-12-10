"""Build OD distribution files + empirical departure-time profiles for Baltimore.

This is the distribution-generation step for parametric agent creation.
The wholerunner (a separate agent) consumes these files to generate
agents on the fly from a target count + a seed, instead of using a fixed
agent file. The file formats below are a contract with that consumer --
do not change the column names or the share convention.

Usage:
    python build_od_distributions.py --peak <input_agent.csv> \
        --warmup <input_agent_warmup.csv> \
        --ee-pairs <ee_od_pairs_crossing_level.csv> --out <folder>

All four arguments are required. Run on the Windows machine where the
inputs live. Stdlib only; the big agent CSVs are streamed row by row
(only the per-OD and per-minute counters are held in memory).

Inputs:
  --peak     baltimore_files_full/input_agent.csv, the converter's
             post-drop internal agent file (245,490 agents; already
             excludes intrazonal and missing-OD agents).
  --warmup   baltimore_base_input_files/input_agent_warmup.csv,
             Halbert's warmup file (275,372 agents, departures 960-1019).
  --ee-pairs ee_od_pairs_crossing_level.csv, the 79 undirected
             crossing-level EE OD pairs (columns from_crossing,
             from_zone, from_node, from_sector, to_crossing, to_zone,
             to_node, to_sector, straight_line_mi).

Outputs (all written to --out, CRLF):
  internal_od_distribution.csv
      columns: from_zone_id, to_zone_id, share
      One row per OD pair from the peak file. share = count/total and
      the shares sum to 1.0. Intrazonal rows (from_zone == to_zone)
      are excluded; the post-drop file should already have none, and
      any found are reported.
  warmup_od_distribution.csv
      columns: from_zone_id, to_zone_id, share
      Same construction from the warmup file. Intrazonal rows are
      excluded and the count is reported.
  ee_od_distribution.csv
      columns: from_zone_id, to_zone_id, from_node_id, to_node_id, share
      158 DIRECTED pairs built from the 79 undirected crossing-level
      pairs (each undirected pair yields both directions), each with
      share = 1/158 (uniform, per Eli's decision).
  internal_departure_profile.csv
      columns: minute, share
      Histogram of departure_time_in_min from the peak file, binned to
      integer minutes (floor). Covers minutes 1020-1079, plus any
      minute actually observed outside that range. share = count/total
      per minute bin and the shares sum to 1.0.
  warmup_departure_profile.csv
      columns: minute, share
      Same, from the warmup file. Covers minutes 960-1019, plus any
      minute actually observed outside that range.

The script prints a summary: row counts in/out for each file, total
agents, distinct OD pairs, verification that each share column sums to
1.0 (within 1e-9), the departure-minute ranges actually observed, and
the intrazonal rows excluded (if any). It exits non-zero if an input is
missing or a share-sum check fails.
"""

import argparse
import csv
import os
import sys
from collections import Counter

# Expected departure-minute windows (inclusive). The profiles cover
# these minutes in full, plus any minute actually observed outside them.
INTERNAL_MIN = 1020
INTERNAL_MAX = 1079
WARMUP_MIN = 960
WARMUP_MAX = 1019

SHARE_TOL = 1e-9


def _clean(v):
    return (v or "").strip()


def _parse_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _parse_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_agent_file(path, label):
    """Stream one agent file, counting OD pairs and departure minutes.

    The departure profile covers the same population as the OD
    distribution: a row counts toward the departure profile only if
    it is in the OD distribution (valid, non-intrazonal OD) and has a
    parseable departure time. A row with a valid OD but a bad
    departure time is in the OD distribution but not the profile.
    Returns a dict of counters and stats.
    """
    od_counts = Counter()
    dep_counts = Counter()
    st = {
        "label": label,
        "rows_read": 0,
        "od_total": 0,
        "intrazonal": 0,
        "od_skipped": 0,
        "dep_total": 0,
        "dep_skipped": 0,
        "dep_min": None,
        "dep_max": None,
    }
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            st["rows_read"] += 1
            fz = _parse_int(row.get("from_zone_id"))
            tz = _parse_int(row.get("to_zone_id"))
            if fz is None or tz is None:
                st["od_skipped"] += 1
                continue
            if fz == tz:
                st["intrazonal"] += 1
                continue
            od_counts[(fz, tz)] += 1
            st["od_total"] += 1
            dep = _parse_float(row.get("departure_time_in_min"))
            if dep is None:
                st["dep_skipped"] += 1
            else:
                minute = int(dep)  # floor to the integer minute bin
                dep_counts[minute] += 1
                st["dep_total"] += 1
                if st["dep_min"] is None or minute < st["dep_min"]:
                    st["dep_min"] = minute
                if st["dep_max"] is None or minute > st["dep_max"]:
                    st["dep_max"] = minute
    st["od_counts"] = od_counts
    st["dep_counts"] = dep_counts
    return st


def write_od_distribution(od_counts, total, out_path):
    """Write from_zone_id, to_zone_id, share. Returns (rows, share_sum)."""
    share_sum = 0.0
    rows = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["from_zone_id", "to_zone_id", "share"])
        for (fz, tz) in sorted(od_counts):
            share = od_counts[(fz, tz)] / total if total else 0.0
            share_sum += share
            w.writerow([fz, tz, repr(share)])
            rows += 1
    return rows, share_sum


def write_departure_profile(dep_counts, total, out_path, exp_min, exp_max):
    """Write minute, share for the expected range plus any observed minute
    outside it. Returns (rows, share_sum, observed_min, observed_max)."""
    if dep_counts:
        obs_min = min(dep_counts)
        obs_max = max(dep_counts)
    else:
        obs_min = None
        obs_max = None
    minutes = set(range(exp_min, exp_max + 1))
    minutes.update(dep_counts)
    share_sum = 0.0
    rows = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["minute", "share"])
        for minute in sorted(minutes):
            share = dep_counts.get(minute, 0) / total if total else 0.0
            share_sum += share
            w.writerow([minute, repr(share)])
            rows += 1
    return rows, share_sum, obs_min, obs_max


def read_ee_pairs(path):
    """Read the undirected crossing-level EE pairs. Returns
    (pairs, rows_read, duplicates_skipped, skipped_bad), where pairs is a
    list of (from_zone, to_zone, from_node, to_node). Duplicate undirected
    pairs (same endpoints in either order) are dropped and reported."""
    pairs = []
    seen = set()
    rows_read = 0
    duplicates = 0
    skipped = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            rows_read += 1
            fz = _parse_int(row.get("from_zone"))
            tz = _parse_int(row.get("to_zone"))
            fn = _parse_int(row.get("from_node"))
            tn = _parse_int(row.get("to_node"))
            if fz is None or tz is None or fn is None or tn is None:
                skipped += 1
                continue
            key = tuple(sorted([(fz, fn), (tz, tn)]))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            pairs.append((fz, tz, fn, tn))
    return pairs, rows_read, duplicates, skipped


def write_ee_distribution(pairs, out_path):
    """Write the directed EE distribution: each undirected pair yields
    both directions, each with share = 1 / (2 * N). Returns
    (rows, share_sum)."""
    n = len(pairs)
    directed = []
    for (fz, tz, fn, tn) in pairs:
        directed.append((fz, tz, fn, tn))
        directed.append((tz, fz, tn, fn))
    share = 1.0 / len(directed) if directed else 0.0
    share_sum = 0.0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["from_zone_id", "to_zone_id", "from_node_id",
                    "to_node_id", "share"])
        for (fz, tz, fn, tn) in sorted(directed):
            share_sum += share
            w.writerow([fz, tz, fn, tn, repr(share)])
    return len(directed), share_sum


def _check(name, share_sum):
    ok = abs(share_sum - 1.0) <= SHARE_TOL
    print("  %s share sum: %.15g  %s" % (name, share_sum, "OK" if ok else "FAIL"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peak", required=True,
                    help="baltimore_files_full/input_agent.csv")
    ap.add_argument("--warmup", required=True,
                    help="baltimore_base_input_files/input_agent_warmup.csv")
    ap.add_argument("--ee-pairs", required=True,
                    help="ee_od_pairs_crossing_level.csv")
    ap.add_argument("--out", required=True,
                    help="output folder for the five distribution files")
    args = ap.parse_args(argv)

    for label, path in (("peak", args.peak), ("warmup", args.warmup),
                        ("ee-pairs", args.ee_pairs)):
        if not os.path.isfile(path):
            print("error: %s file not found: %s" % (label, path),
                  file=sys.stderr)
            return 1

    os.makedirs(args.out, exist_ok=True)
    all_ok = True

    # --- internal (peak) ---
    print("internal (peak): %s" % args.peak)
    peak = read_agent_file(args.peak, "internal")
    print("  rows read: %d, agents in OD distribution: %d, "
          "distinct OD pairs: %d"
          % (peak["rows_read"], peak["od_total"], len(peak["od_counts"])))
    print("  intrazonal rows excluded: %d, rows skipped (bad zone id): %d"
          % (peak["intrazonal"], peak["od_skipped"]))
    out_internal_od = os.path.join(args.out, "internal_od_distribution.csv")
    n, s = write_od_distribution(peak["od_counts"], peak["od_total"],
                                 out_internal_od)
    print("  wrote %s (%d rows)" % (out_internal_od, n))
    all_ok &= _check("internal OD", s)

    out_internal_dep = os.path.join(args.out,
                                    "internal_departure_profile.csv")
    n, s, omin, omax = write_departure_profile(
        peak["dep_counts"], peak["dep_total"], out_internal_dep,
        INTERNAL_MIN, INTERNAL_MAX)
    print("  departure profile: %d agents, minutes observed %s-%s "
          "(expected %d-%d), rows skipped (bad departure): %d"
          % (peak["dep_total"], omin, omax, INTERNAL_MIN, INTERNAL_MAX,
             peak["dep_skipped"]))
    if omin is not None and (omin < INTERNAL_MIN or omax > INTERNAL_MAX):
        print("  NOTE: observed departures fall outside the expected "
              "window %d-%d; those minutes are included in the profile."
              % (INTERNAL_MIN, INTERNAL_MAX))
    print("  wrote %s (%d rows)" % (out_internal_dep, n))
    all_ok &= _check("internal departure", s)

    # --- warmup ---
    print("warmup: %s" % args.warmup)
    warm = read_agent_file(args.warmup, "warmup")
    print("  rows read: %d, agents in OD distribution: %d, "
          "distinct OD pairs: %d"
          % (warm["rows_read"], warm["od_total"], len(warm["od_counts"])))
    print("  intrazonal rows excluded: %d, rows skipped (bad zone id): %d"
          % (warm["intrazonal"], warm["od_skipped"]))
    out_warm_od = os.path.join(args.out, "warmup_od_distribution.csv")
    n, s = write_od_distribution(warm["od_counts"], warm["od_total"],
                                 out_warm_od)
    print("  wrote %s (%d rows)" % (out_warm_od, n))
    all_ok &= _check("warmup OD", s)

    out_warm_dep = os.path.join(args.out, "warmup_departure_profile.csv")
    n, s, omin, omax = write_departure_profile(
        warm["dep_counts"], warm["dep_total"], out_warm_dep,
        WARMUP_MIN, WARMUP_MAX)
    print("  departure profile: %d agents, minutes observed %s-%s "
          "(expected %d-%d), rows skipped (bad departure): %d"
          % (warm["dep_total"], omin, omax, WARMUP_MIN, WARMUP_MAX,
             warm["dep_skipped"]))
    if omin is not None and (omin < WARMUP_MIN or omax > WARMUP_MAX):
        print("  NOTE: observed departures fall outside the expected "
              "window %d-%d; those minutes are included in the profile."
              % (WARMUP_MIN, WARMUP_MAX))
    print("  wrote %s (%d rows)" % (out_warm_dep, n))
    all_ok &= _check("warmup departure", s)

    # --- EE ---
    print("EE pairs: %s" % args.ee_pairs)
    pairs, rows_read, dups, skipped = read_ee_pairs(args.ee_pairs)
    print("  rows read: %d, undirected pairs kept: %d, duplicates "
          "skipped: %d, rows skipped (bad ids): %d"
          % (rows_read, len(pairs), dups, skipped))
    if len(pairs) != 79:
        print("  NOTE: expected 79 undirected EE pairs, found %d; the "
              "directed file below uses share = 1/(2*%d)."
              % (len(pairs), len(pairs)))
    out_ee = os.path.join(args.out, "ee_od_distribution.csv")
    n, s = write_ee_distribution(pairs, out_ee)
    print("  wrote %s (%d directed rows, share = 1/%d each)"
          % (out_ee, n, n))
    all_ok &= _check("EE OD", s)

    print("done." if all_ok else "DONE WITH FAILURES (see FAIL above).")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

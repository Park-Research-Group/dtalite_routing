#!/usr/bin/env python3
"""warmup_check.py -- did frozen warmup nuke the Baltimore network?

Reads a finished calibration results dir (UE job) and reports the three
checks agreed before launch:
  1. Hourly link loading: vol_h17 is the warmup hour (16:00-17:00
     travel, hour-ending bins), vol_h18 the peak hour (17:00-18:00).
     Per hour: network volume total, V/C distribution over links
     (vol_h / link_capacity_in_vhc_per_hour), links over capacity.
  2. Travel time vs free flow from output_LinkMOE.csv: volume-weighted
     tt/ff ratio, total delay veh-hrs, links with tt/ff > 2 and > 3.
  3. Agent completion by ID band from output_agent.csv (internal
     < 60M, EE 60-70M, warmup >= 70M) against the launched counts,
     travel-time distribution per band, and -- when a departure column
     is present -- the share of warmup agents still travelling after
     17:00 (minute 1020), i.e. spilling into the peak.

Usage:
  python warmup_check_v2.py results_cal_new
  python warmup_check_v2.py results_cal_700k --internal 700000 --warmup 789314

v2 (2026-12-17): completion now reads complete_flag (same values as
wholerunner._row_completed) instead of counting every row as completed;
tt stats cover completed agents only; warmup spill is split into
completed-spill vs never-completed; launched counts are no longer
hardcoded to the 834k run; the delay line states its link basis.

Files are found recursively under the results dir (output_LinkMOE.csv
and output_agent.csv, preferring test1/ue/full_results). Stdlib only.
Read-only: nothing in the results tree is modified.
"""

import argparse
import csv
import glob
import os
import sys


def norm_headers(fieldnames):
    return {c.strip().lower(): c for c in fieldnames if c and c.strip()}


def find_file(root, name):
    hits = sorted(glob.glob(os.path.join(root, "**", name),
                            recursive=True))
    if not hits:
        return None
    for h in hits:
        if os.path.join("test1", "ue", "full_results") in h:
            return h
    return hits[0]


def pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    i = min(int(q * len(sorted_vals)), len(sorted_vals) - 1)
    return sorted_vals[i]


def band(agent_id):
    try:
        aid = int(float(agent_id))
    except (TypeError, ValueError):
        return "internal"
    if aid >= 70000000:
        return "warmup"
    if aid >= 60000000:
        return "ee"
    return "internal"


def check_linkmoe(path):
    print("LinkMOE: %s" % path)
    hours = {}          # h -> [vol_total, [vc, ...]]
    delay_min = 0.0
    tt_w = ff_w = 0.0   # volume-weighted tt / ff sums
    over2 = over3 = 0
    worst = []          # (vc17, from, to, name, vol17, cap)
    n = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = norm_headers(reader.fieldnames or [])
        need = ("travel_time", "free-flow_travel_time",
                "total_link_volume", "link_capacity_in_vhc_per_hour")
        missing = [k for k in need if k not in cols]
        if missing:
            print("  MISSING columns %s -- cannot check" % missing)
            print("  columns present: %s" % sorted(cols))
            return
        vol_cols = {}
        for h in range(1, 25):
            key = "vol_h%d" % h
            if key in cols:
                vol_cols[h] = cols[key]
        if not vol_cols:
            print("  no vol_hN columns -- hourly check unavailable")
        name_c = cols.get("name")
        from_c = cols.get("from_node_id")
        to_c = cols.get("to_node_id")
        for row in reader:
            try:
                tt = float(row[cols["travel_time"]])
                ff = float(row[cols["free-flow_travel_time"]])
                vol = float(row[cols["total_link_volume"]])
                cap = float(row[cols["link_capacity_in_vhc_per_hour"]])
            except (TypeError, ValueError):
                continue
            if tt != tt or ff != ff or vol != vol or cap != cap:
                continue
            n += 1
            delay_min += (tt - ff) * vol
            tt_w += tt * vol
            ff_w += ff * vol
            if ff > 0 and vol > 0:
                if tt / ff > 2.0:
                    over2 += 1
                if tt / ff > 3.0:
                    over3 += 1
            for h, c in vol_cols.items():
                try:
                    v = float(row[c] or 0)
                except ValueError:
                    v = 0.0
                slot = hours.setdefault(h, [0.0, []])
                slot[0] += v
                if cap > 0 and v > 0:
                    slot[1].append(v / cap)
                    if h == 17:
                        worst.append((v / cap,
                                      row.get(from_c, "?") if from_c else "?",
                                      row.get(to_c, "?") if to_c else "?",
                                      row.get(name_c, "") if name_c else "",
                                      v, cap))
    print("  links read: %d" % n)
    print("  hourly loading (hour-ending bins; h17 = 16:00-17:00 "
          "warmup, h18 = 17:00-18:00 peak):")
    for h in sorted(hours):
        total, vcs = hours[h]
        if total <= 0:
            continue
        vcs.sort()
        print("    vol_h%-2d total %12.0f  links>0 %6d  V/C p50 %.2f "
              "p95 %.2f max %.2f  V/C>0.8: %d  V/C>1: %d"
              % (h, total, len(vcs), pct(vcs, 0.50), pct(vcs, 0.95),
                 vcs[-1] if vcs else float("nan"),
                 sum(1 for x in vcs if x > 0.8),
                 sum(1 for x in vcs if x > 1.0)))
    if ff_w > 0:
        print("  travel time vs free flow (volume-weighted): "
              "tt/ff = %.3f" % (tt_w / ff_w))
    print("  link-basis delay: %.1f veh-hrs (whole window, all bands,"
          " period-avg tt x total_link_volume; NOT comparable to"
          " summary veh_hrs, which is peak completed internal only)"
          % (delay_min / 60.0))
    print("  links with tt/ff > 2: %d   > 3: %d (volume > 0)"
          % (over2, over3))
    worst.sort(reverse=True)
    if worst:
        print("  worst warmup-hour (vol_h17) V/C links:")
        for vc, u, v, name, vol, cap in worst[:15]:
            print("    %s -> %s  V/C %.2f  vol %.0f cap %.0f  %s"
                  % (u, v, vc, vol, cap, name))


def row_completed(row, cols):
    """Same rule as wholerunner._row_completed: no complete_flag
    column means legacy all-complete; otherwise only c/complete/
    completed/1/true/yes count."""
    flag_c = cols.get("complete_flag")
    if flag_c is None:
        return True
    return (row.get(flag_c) or "").strip().lower() in (
        "c", "complete", "completed", "1", "true", "yes")


def check_agents(path, expected):
    print("Agents: %s" % path)
    counts = {"internal": 0, "ee": 0, "warmup": 0}
    done = {"internal": 0, "ee": 0, "warmup": 0}
    tts = {"internal": [], "ee": [], "warmup": []}
    spill_done = 0
    spill_seen = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = norm_headers(reader.fieldnames or [])
        if "agent_id" not in cols:
            print("  MISSING agent_id -- cannot check")
            print("  columns present: %s" % sorted(cols))
            return
        if "complete_flag" not in cols:
            print("  no complete_flag column -- treating all rows"
                  " as completed (legacy format)")
        tt_c = None
        for key, orig in cols.items():
            if "travel_time" in key and "min" in key:
                tt_c = orig
                break
        dep_c = cols.get("departure_time_in_min")
        for row in reader:
            b = band(row.get(cols["agent_id"]) or "")
            counts[b] += 1
            completed = row_completed(row, cols)
            if completed:
                done[b] += 1
            tt = None
            if tt_c:
                try:
                    tt = float(row[tt_c])
                except (TypeError, ValueError):
                    tt = None
                if tt is not None and tt != tt:
                    tt = None
            if completed and tt is not None:
                tts[b].append(tt)
            if b == "warmup" and dep_c and completed and tt is not None:
                try:
                    dep = float(row[dep_c])
                except (TypeError, ValueError):
                    dep = None
                if dep is not None:
                    spill_seen += 1
                    if dep + tt > 1020.0:
                        spill_done += 1
    for b in ("internal", "ee", "warmup"):
        exp = expected.get(b)
        line = ("  %-8s rows %d  completed %d (%.2f%% of rows)"
                % (b, counts[b], done[b],
                   100.0 * done[b] / counts[b] if counts[b] else 0.0))
        if exp:
            line += "  expected launched %d" % exp
        vals = sorted(tts[b])
        if vals:
            line += ("  tt min (completed): mean %.2f median %.2f"
                     " p95 %.2f max %.2f"
                     % (sum(vals) / len(vals), pct(vals, 0.50),
                        pct(vals, 0.95), vals[-1]))
        print(line)
    wu_incomplete = counts["warmup"] - done["warmup"]
    if spill_seen or wu_incomplete:
        total_spill = spill_done + wu_incomplete
        denom = counts["warmup"]
        print("  warmup still travelling after 17:00: %d of %d "
              "(%.2f%%) = %d completed-spill + %d never-completed"
              % (total_spill, denom,
                 100.0 * total_spill / denom if denom else 0.0,
                 spill_done, wu_incomplete))
    else:
        print("  warmup spillover: no departure column, not computed")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir")
    ap.add_argument("--internal", type=int, default=None,
                    help="expected launched internal (optional)")
    ap.add_argument("--warmup", type=int, default=None,
                    help="expected launched warmup (optional)")
    ap.add_argument("--ee", type=int, default=None,
                    help="expected launched EE (optional)")
    args = ap.parse_args()
    if not os.path.isdir(args.results_dir):
        print("not a directory: %s" % args.results_dir)
        return 1
    linkmoe = find_file(args.results_dir, "output_LinkMOE.csv")
    agents = find_file(args.results_dir, "output_agent.csv")
    if linkmoe:
        check_linkmoe(linkmoe)
    else:
        print("no output_LinkMOE.csv under %s (run not collected yet?)"
              % args.results_dir)
    print()
    if agents:
        check_agents(agents, {"internal": args.internal,
                              "warmup": args.warmup, "ee": args.ee})
    else:
        print("no output_agent.csv under %s (run not collected yet?)"
              % args.results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

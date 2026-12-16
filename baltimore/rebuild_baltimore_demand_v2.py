#!/usr/bin/env python3
"""Rebuild Baltimore demand + choice sets into one baltimore_files folder.

One command on the lab machine:

  python rebuild_baltimore_demand.py ^
      --trips-dir "D:\\Key Bridge Code\\Proposed system all" ^
      --network-dir baltimore_base_input_files ^
      --ee-pairs baltimore_base_input_files\\ee_od_pairs_crossing_level.csv ^
      --out baltimore_files --workers 8

Stages:
  1. EE crossing entry/exit counterparts (find_ee_counterparts.py)
  2. Demand distributions from the raw trip tables
     (build_demand_distributions.py), with the Halbert 276,757
     reproduction gate and the affine coordinate-transform fit.
  3. Fold EI/IE shares into the internal/warmup distributions so the
     existing wholerunner contract works unchanged: EI/IE and
     intrazonal agents are guided, in the internal ID band, counted
     in satisfaction; EE stays frozen background. Choice sets union
     by (from_zone, to_zone) key, guided categories first.
  4. Choice sets (build_choice_sets.py): k=5, penalty x1.5,
     85% overlap, internal + EI/IE + intrazonal + EE merged.

Output layout:
  baltimore_files\\network\\     input_link/node (+ DTASettings,
                                 input_zone copied when present)
  baltimore_files\\demand\\      distributions + departure profiles
  baltimore_files\\choice_sets\\ choice_sets.pkl, ee_choice_sets.pkl
  baltimore_files\\audit\\       manifest, zone mapping, crossings,
                                 coverage report

Refuses to write into a non-empty output folder without --force.
Sibling modules build_demand_distributions.py, build_choice_sets.py
and find_ee_counterparts.py must sit next to this script.
"""

import argparse
import csv
import datetime
import hashlib
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_choice_sets
import build_demand_distributions
import find_ee_counterparts


def log(msg):
    print("[rebuild] %s" % msg, flush=True)


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path, fieldnames, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames,
                                lineterminator="\r\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fold_distributions(demand_dir, base_name, extra_name, base_legs,
                       extra_legs):
    """Fold extra (EI/IE) shares into base (internal) distribution.

    Shares are reweighted by exact leg counts so the folded file sums
    to 1 over the whole guided population. Extra rows keep their node
    columns (the runner ignores them; the choice-set builder uses
    them to place EI/IE tasks at crossing entry/exit nodes).
    Returns the folded row count.
    """
    base_path = os.path.join(demand_dir, base_name)
    extra_path = os.path.join(demand_dir, extra_name)
    total = base_legs + extra_legs
    if total <= 0:
        raise ValueError("no legs to fold: %s + %s" % (base_name,
                                                       extra_name))
    rows = []
    for row in read_csv_rows(base_path):
        rows.append({
            "from_zone_id": row["from_zone_id"],
            "to_zone_id": row["to_zone_id"],
            "from_node_id": row.get("from_node_id", ""),
            "to_node_id": row.get("to_node_id", ""),
            "share": repr(float(row["share"]) * base_legs / total),
        })
    if extra_legs > 0 and os.path.isfile(extra_path):
        for row in read_csv_rows(extra_path):
            rows.append({
                "from_zone_id": row["from_zone_id"],
                "to_zone_id": row["to_zone_id"],
                "from_node_id": row.get("from_node_id", ""),
                "to_node_id": row.get("to_node_id", ""),
                "share": repr(float(row["share"]) * extra_legs / total),
            })
    share_sum = sum(float(r["share"]) for r in rows)
    if abs(share_sum - 1.0) > 1e-9:
        raise ValueError("folded %s shares sum to %.15g, not 1"
                         % (base_name, share_sum))
    write_csv_rows(base_path,
                   ["from_zone_id", "to_zone_id", "from_node_id",
                    "to_node_id", "share"], rows)
    return len(rows)


def fold_profiles(demand_dir, base_name, extra_name, base_legs,
                  extra_legs):
    """Fold an EI/IE departure profile into the internal profile."""
    base_path = os.path.join(demand_dir, base_name)
    extra_path = os.path.join(demand_dir, extra_name)
    total = base_legs + extra_legs
    shares = {}
    for path, legs in ((base_path, base_legs), (extra_path, extra_legs)):
        if legs <= 0 or not os.path.isfile(path):
            continue
        for row in read_csv_rows(path):
            minute = row.get("minute") or row.get("departure_minute")
            share = row.get("share")
            if minute is None or share is None:
                raise ValueError("unexpected profile columns in %s: %s"
                                 % (path, sorted(row)))
            shares[int(float(minute))] = (
                shares.get(int(float(minute)), 0.0)
                + float(share) * legs / total)
    rows = [{"minute": m, "share": repr(shares[m])}
            for m in sorted(shares)]
    share_sum = sum(float(r["share"]) for r in rows)
    if abs(share_sum - 1.0) > 1e-9:
        raise ValueError("folded %s shares sum to %.15g, not 1"
                         % (base_name, share_sum))
    write_csv_rows(base_path, ["minute", "share"], rows)
    return len(rows)


def adapt_intrazonal_samples(demand_dir):
    """Convert Builder 1 endpoint pairs to Builder 2 samples format."""
    src = os.path.join(demand_dir, "intrazonal_endpoint_pairs.csv")
    dst = os.path.join(demand_dir, "intrazonal_endpoint_samples.csv")
    if not os.path.isfile(src):
        log("WARNING: no intrazonal_endpoint_pairs.csv; diagonal "
            "choice-set entries will be reported zero")
        return 0
    rows = []
    for row in read_csv_rows(src):
        rows.append({
            "zone_id": row["zone_id"],
            "from_lon": row["from_lon"],
            "from_lat": row["from_lat"],
            "to_lon": row["to_lon"],
            "to_lat": row["to_lat"],
            "weight": row.get("represented_count")
                      or row.get("share_within_zone") or 1,
        })
    write_csv_rows(dst, ["zone_id", "from_lon", "from_lat", "to_lon",
                         "to_lat", "weight"], rows)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trips-dir", required=True,
                    help="folder with Intraflow/Inflow/OutflowTrips.csv")
    ap.add_argument("--network-dir", required=True,
                    help="folder with input_link.csv / input_node.csv")
    ap.add_argument("--ee-pairs", required=True,
                    help="undirected crossing pairs CSV "
                         "(ee_od_pairs_crossing_level.csv)")
    ap.add_argument("--out", default="baltimore_files",
                    help="output folder (default baltimore_files)")
    ap.add_argument("--workers", type=int, default=1,
                    help="choice-set Dijkstra workers (default 1)")
    ap.add_argument("--halbert-gate", type=int, default=276757,
                    help="expected Halbert reproduction count")
    ap.add_argument("--force", action="store_true",
                    help="write into a non-empty output folder")
    ap.add_argument("--allow-zero-pairs", action="store_true",
                    help="accept OD pairs with no choice-set path")
    ap.add_argument("--endpoint-sample-cap", type=int, default=100,
                    help="sampled real trip ends per zone pair "
                         "(default 100)")
    ap.add_argument("--allow-missing-engine-inputs",
                    action="store_true",
                    help="proceed (and print the launch command) "
                         "even if DTALite engine inputs are missing "
                         "from --network-dir; default is fatal, "
                         "because the runner dies in sandbox setup "
                         "without them")
    ap.add_argument("--endpoint-max-distinct-per-pair", type=int,
                    default=5,
                    help="max distinct routes per connector pair "
                         "(default 5; 0 = slots)")
    args = ap.parse_args(argv)
    t0 = time.time()

    out = args.out
    if os.path.isdir(out) and os.listdir(out) and not args.force:
        print("ERROR: %s exists and is not empty. Rename it (e.g. "
              "baltimore_files_old) or pass --force." % out)
        return 2
    dirs = {}
    for sub in ("network", "demand", "choice_sets", "audit"):
        dirs[sub] = os.path.join(out, sub)
    if args.force and os.path.isdir(out):
        # Purge managed outputs so a --force rebuild cannot merge
        # into stale files from a prior layout/build (e.g. an old
        # choice_sets.pkl sitting in network/). Only the four
        # managed subfolders and the completion stamp are touched;
        # anything else in the output folder is left alone.
        for sub in dirs:
            if os.path.isdir(dirs[sub]):
                shutil.rmtree(dirs[sub])
                log("force: purged %s" % dirs[sub])
        stamp = os.path.join(out, "BUILD_COMPLETE.txt")
        if os.path.isfile(stamp):
            os.remove(stamp)
    for sub in dirs:
        os.makedirs(dirs[sub], exist_ok=True)

    # --- network copy ---
    # The runner expects --data-dir to be a COMPLETE DTALite input
    # folder. Copy every engine input present in --network-dir, not
    # just link/node/settings/zone: the 2026-12-15 calibration died
    # in sandbox setup patching input_demand_file_list.csv because
    # the subfolder layout omitted it and the other engine inputs.
    engine_inputs = (
        "input_link.csv", "input_node.csv", "DTASettings.txt",
        "input_zone.csv", "DTALite.exe", "baltimore_config.json",
        "input_activity_location.csv", "input_demand.csv",
        "input_demand_file_list.csv", "input_demand_type.csv",
        "input_link_type.csv", "input_movement.csv",
        "input_node_control_type.csv", "input_scenario_settings.csv",
        "optional_MOE_settings.csv",
        "optional_vehicle_emission_rate.csv",
        "optional_vehicle_type.csv", "SiouxFalls_net.xlsx")
    missing_engine = []
    for name in engine_inputs:
        src = os.path.join(args.network_dir, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(dirs["network"], name))
            log("network: copied %s" % name)
        elif name in ("input_link.csv", "input_node.csv"):
            print("ERROR: %s not found in %s" % (name, args.network_dir))
            return 2
        else:
            missing_engine.append(name)
            log("network: WARNING %s not in %s; copy it into %s "
                "before running the battery"
                % (name, args.network_dir, dirs["network"]))
    if missing_engine:
        log("network: %d engine input(s) missing from %s: %s -- the "
            "runner will fail in sandbox setup until they are copied "
            "into %s" % (len(missing_engine), args.network_dir,
                         ", ".join(missing_engine), dirs["network"]))
        if not args.allow_missing_engine_inputs:
            print("ERROR: missing DTALite engine input(s): %s. "
                  "Copy them into %s (or pass "
                  "--allow-missing-engine-inputs for a partial "
                  "build; no launch command will be printed)."
                  % (", ".join(missing_engine), args.network_dir))
            return 2

    # --- stage 1: EE counterparts ---
    log("stage 1: EE crossing entry/exit counterparts")
    rc = find_ee_counterparts.main(
        ["--src", args.network_dir, "--pairs", args.ee_pairs,
         "--out-dir", dirs["audit"]])
    if rc != 0:
        print("ERROR: counterpart finder failed (rc=%d)" % rc)
        return rc
    crossings = os.path.join(dirs["audit"], "ee_crossings_entry_exit.csv")
    directed = os.path.join(dirs["audit"], "ee_od_pairs_directed.csv")

    # --- stage 2: demand distributions ---
    log("stage 2: demand distributions from raw trip tables")
    summary = build_demand_distributions.build_demand(
        args.trips_dir,
        os.path.join(args.network_dir, "input_node.csv"),
        crossings, directed, dirs["demand"], dirs["audit"],
        ee_directed=True, halbert_gate=args.halbert_gate,
        endpoint_sample_cap=args.endpoint_sample_cap)
    legs = summary["legs"]
    written = summary["written"]
    log("demand legs: peak II %d, peak EI/IE %d, peak EE(data) %d, "
        "warmup II %d, warmup EI/IE %d"
        % (legs["peak_II"], legs["peak_EI_IE"], legs["peak_EE_data"],
           legs["warmup_II"], legs["warmup_EI_IE"]))

    # --- stage 3: fold EI/IE into guided distributions ---
    log("stage 3: folding EI/IE into internal/warmup distributions")
    fold_distributions(dirs["demand"], "internal_od_distribution.csv",
                       "ei_ie_od_distribution.csv",
                       written["internal"]["legs"],
                       written["ei_ie"]["legs"])
    fold_distributions(dirs["demand"], "warmup_od_distribution.csv",
                       "warmup_ei_ie_od_distribution.csv",
                       written["warmup"]["legs"],
                       written["warmup_ei_ie"]["legs"])
    fold_profiles(dirs["demand"], "internal_departure_profile.csv",
                  "ei_ie_departure_profile.csv",
                  written["dep_internal"]["legs"],
                  written["dep_ei_ie"]["legs"])
    fold_profiles(dirs["demand"], "warmup_departure_profile.csv",
                  "warmup_ei_ie_departure_profile.csv",
                  written["dep_warmup"]["legs"],
                  written["dep_warmup_ei_ie"]["legs"])
    n_intra = adapt_intrazonal_samples(dirs["demand"])
    log("intrazonal endpoint samples: %d rows" % n_intra)

    # --- stage 4: choice sets ---
    log("stage 4: choice sets (workers=%d)" % args.workers)
    result = build_choice_sets.build_all(
        dirs["network"], dirs["demand"], dirs["choice_sets"],
        dirs["audit"], workers=args.workers,
        ee_pairs_path=directed,
        endpoint_max_distinct=args.endpoint_max_distinct_per_pair,
        require_endpoint_samples=True)
    zero = len(result["coverage"]["zero"])
    log("choice sets: %d keys, zero-path pairs: %s"
        % (len(result["choice"]), zero))

    guided = legs["peak_II"] + legs["peak_EI_IE"]
    warmup = legs["warmup_II"] + legs["warmup_EI_IE"]
    fatal_zero = [z for z in result["coverage"]["zero"]
                  if z["category"] != "intrazonal"]
    if zero and not fatal_zero:
        log("note: %d intrazonal endpoint pair(s) snapped to a "
            "single node and got no path; diagonal entries use the "
            "remaining endpoint pairs" % zero)
    if fatal_zero and not args.allow_zero_pairs:
        print("ERROR: %d OD pair(s) got no path; see audit\\"
              "choice_set_zero_pairs.csv (pass --allow-zero-pairs to "
              "accept)" % len(fatal_zero))
        return 3
    # Completion stamp, written last on success only: a folder
    # without it is a partial/stale build and must not be launched.
    stamp_path = os.path.join(out, "BUILD_COMPLETE.txt")
    with open(stamp_path, "w", newline="") as fh:
        fh.write("built: %s\r\n" % datetime.datetime.now().isoformat(
            timespec="seconds"))
        fh.write("guided_peak_agents: %d\r\n" % guided)
        fh.write("warmup_agents: %d\r\n" % warmup)
        fh.write("choice_set_keys: %d\r\n" % len(result["choice"]))
        fh.write("zero_path_pairs: %d (fatal %d)\r\n"
                 % (zero, len(fatal_zero)))
        for name in ("choice_sets.pkl", "ee_choice_sets.pkl"):
            path = os.path.join(dirs["choice_sets"], name)
            digest = hashlib.md5()
            with open(path, "rb") as pf:
                for chunk in iter(lambda: pf.read(1 << 20), b""):
                    digest.update(chunk)
            fh.write("%s: %d bytes md5 %s\r\n"
                     % (name, os.path.getsize(path),
                        digest.hexdigest()))
    log("wrote %s" % stamp_path)
    log("done in %.1f min" % ((time.time() - t0) / 60.0))
    log("agent counts: guided peak %d + warmup %d = %d total "
        "before EE" % (guided, warmup, guided + warmup))
    log("EE note: the raw tables contain no EE through legs by "
        "construction (peak EE(data)=%d), so EE is not data-sized "
        "here. The command below is the EE=0 internal-fit baseline; "
        "replace --ee-agents with the fitted level for the highway "
        "sweep." % legs["peak_EE_data"])
    log("internal-fit calibration command (EE=0 baseline):")
    print("python wholerunner_baltimore\\wholerunner.py "
          "--network baltimore --mode calibration "
          "--data-dir %s\\network --dist-dir %s\\demand "
          "--choice-sets-dir %s\\choice_sets "
          "--agents %d --ee-agents 0 --warmup-agents %d "
          "--seed 42 --tests 1 --results-dir results_cal_new"
          % (out, out, out, guided, warmup))
    return 0


if __name__ == "__main__":
    sys.exit(main())

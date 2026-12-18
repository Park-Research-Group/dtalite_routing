#!/usr/bin/env python3
"""Rebuild Baltimore demand + choice sets into one baltimore_files folder.

One command on the lab machine:

  python baltimore\rebuild_baltimore_demand_v2.py ^
      --trips-dir "D:\\Key Bridge Code\\Proposed system all" ^
      --network-dir baltimore_base_input_files ^
      --ee-pairs baltimore_base_input_files\\ee_od_pairs_crossing_level.csv ^
      --out baltimore_files --workers 8

Stages:
  1. EE crossing entry/exit counterparts (find_ee_counterparts.py)
  2. Demand distributions from the raw trip tables
     (build_demand_distributions.py), with the Halbert 276,757
     reproduction gate and the affine coordinate-transform fit.
     EI/IE external ends are placed here by ei_ie_gateways.py in
     three tiers (snapped to real streets, nearby boundary
     crossings with capacity-aware spilling, far highway crossings
     by bearing), each gateway and snapped external zone under its
     own pseudo zone id. This script then appends those ids to the
     output network's input_zone.csv. Don't skip that in a hand
     rebuild: the engine silently skips an agent whose zone isn't
     defined there, so EI/IE would vanish without an error.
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
Sibling modules build_demand_distributions.py, ei_ie_gateways.py,
build_choice_sets.py and find_ee_counterparts.py must sit next to
this script. EE is stage 1 and nothing else; the gateway work
doesn't touch its crossings, pairs, or frozen construction.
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
import ei_ie_gateways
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


def append_pseudo_zones(network_dir, demand_dir):
    """Define the EI/IE pseudo zones in the output input_zone.csv.

    This is the step that makes pseudo zones safe. The engine reads
    input_zone.csv into a zone map and silently skips any agent
    whose from/to zone isn't in it (pysim/network.py mirrors
    Agent.cpp here), while a defined zone whose agents carry real
    endpoint nodes needs no centroid and no activity locations.
    Ids were allocated above every existing id, so an overlap here
    means the network copy and the demand build disagree, and
    that's fatal rather than something to paper over.
    """
    pseudo_path = os.path.join(demand_dir, "ei_ie_pseudo_zones.csv")
    zone_path = os.path.join(network_dir, "input_zone.csv")
    pseudo = read_csv_rows(pseudo_path)
    if not os.path.isfile(zone_path) and pseudo:
        raise ValueError(
            "%s doesn't exist, so %d EI/IE pseudo zones aren't "
            "defined anywhere and the engine would silently skip "
            "every EI/IE agent. This is fatal even with "
            "--allow-missing-engine-inputs; copy the real "
            "input_zone.csv into the network folder and rerun."
            % (zone_path, len(pseudo)))
    if not os.path.isfile(zone_path):
        return 0
    with open(zone_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "zone_id" not in fields:
        raise ValueError("%s has no zone_id column (columns: %s)"
                         % (zone_path, fields))
    existing = {int(float(r["zone_id"])) for r in rows
                if (r.get("zone_id") or "").strip()}
    overlap = sorted(existing & {int(r["pseudo_zone_id"])
                                 for r in pseudo})
    if overlap:
        raise ValueError(
            "EI/IE pseudo zone ids %s already exist in %s; the "
            "demand build allocated them against a different zone "
            "file" % (overlap[:10], zone_path))
    for r in pseudo:
        row = {f: "" for f in fields}
        row["zone_id"] = r["pseudo_zone_id"]
        for col in ("lon", "x_coord", "longitude"):
            if col in row:
                row[col] = r["lon"]
        for col in ("lat", "y_coord", "latitude"):
            if col in row:
                row[col] = r["lat"]
        if "geometry" in row:
            row["geometry"] = "POINT (%s %s)" % (r["lon"], r["lat"])
        rows.append(row)
    write_csv_rows(zone_path, fields, rows)
    log("network: input_zone.csv now defines %d zones (%d original "
        "+ %d EI/IE pseudo zones, ids %s..%s)"
        % (len(rows), len(existing), len(pseudo),
           pseudo[0]["pseudo_zone_id"] if pseudo else "-",
           pseudo[-1]["pseudo_zone_id"] if pseudo else "-"))
    return len(pseudo)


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
                    help="accept zone pairs with no choice-set path")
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
    ap.add_argument("--gateway-snap-mi", type=float, default=1.0,
                    help="tier 1: EI/IE external ends this close to a "
                         "direction-usable node load at real streets "
                         "(default 1.0 mi, matching internal "
                         "endpoint snapping)")
    ap.add_argument("--gateway-far-mi", type=float, default=25.0,
                    help="tier 3: ends farther than this from every "
                         "direction-capable crossing use highway "
                         "crossings only, ranked by detour off the "
                         "trip line (default 25 mi)")
    ap.add_argument("--gateway-target-util", type=float, default=0.80,
                    help="capacity-aware spilling target as a share "
                         "of hourly link capacity, external demand "
                         "alone and per window (default 0.80; the "
                         "headroom is for internal traffic on shared "
                         "links, and 80%% is already generous)")
    ap.add_argument("--gateway-min-class", default="tertiary",
                    choices=ei_ie_gateways.CLASSES,
                    help="weakest road class that counts as an EI/IE "
                         "gateway (default tertiary, the audited set)")
    ap.add_argument("--gateway-spill-mi", type=float, default=5.0,
                    help="tier-2 spill window beyond the nearest "
                         "crossing (default 5 mi; past it ceilings "
                         "step up locally)")
    ap.add_argument("--gateway-spill-detour-mi", type=float, default=10.0,
                    help="tier-3 spill window in detour miles "
                         "(default 10)")
    ap.add_argument("--gateway-spill-candidates", type=int, default=25,
                    help="most crossings one unit may spill across "
                         "(default 25)")
    ap.add_argument("--gateway-min-centroid-mi", type=float, default=0.0,
                    help="drop candidate stubs closer than this to a "
                         "zone centroid (default 0: keep the full "
                         "approved set, interior stubs included)")
    ap.add_argument("--endpoint-max-distinct-per-pair", type=int,
                    default=5,
                    help="max distinct routes per connector pair "
                         "(default 5; 0 = slots)")
    args = ap.parse_args(argv)
    t0 = time.time()

    # Validate inputs before --force purges anything. The old order
    # could delete a good build and only then discover a typo'd
    # trips folder.
    required = [os.path.join(args.trips_dir, n) for n in
                ("IntraflowTrips.csv", "InflowTrips.csv",
                 "OutflowTrips.csv")]
    required += [os.path.join(args.network_dir, n) for n in
                 ("input_link.csv", "input_node.csv", "input_zone.csv")]
    required.append(args.ee_pairs)
    missing_inputs = [q for q in required if not os.path.isfile(q)]
    if missing_inputs:
        print("ERROR: missing input(s), nothing touched: %s"
              % ", ".join(missing_inputs))
        return 2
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
        endpoint_sample_cap=args.endpoint_sample_cap,
        link_path=os.path.join(args.network_dir, "input_link.csv"),
        zone_path=os.path.join(args.network_dir, "input_zone.csv"),
        gateway_snap_mi=args.gateway_snap_mi,
        gateway_far_mi=args.gateway_far_mi,
        gateway_target_util=args.gateway_target_util,
        gateway_min_class=args.gateway_min_class,
        gateway_min_centroid_mi=args.gateway_min_centroid_mi,
        gateway_spill_mi=args.gateway_spill_mi,
        gateway_spill_detour_mi=args.gateway_spill_detour_mi,
        gateway_spill_candidates=args.gateway_spill_candidates)
    legs = summary["legs"]
    written = summary["written"]
    log("demand legs: peak II %d, peak EI/IE %d, peak EE(data) %d, "
        "warmup II %d, warmup EI/IE %d"
        % (legs["peak_II"], legs["peak_EI_IE"], legs["peak_EE_data"],
           legs["warmup_II"], legs["warmup_EI_IE"]))

    n_pseudo = append_pseudo_zones(dirs["network"], dirs["demand"])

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
        print("ERROR: %d zone pair(s) got no path; see audit\\"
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
        gw = summary["ei_ie_gateways"]
        fh.write("ei_ie_gateways: %d candidates, %d gateway nodes "
                 "used, %d snapped external zones, %d pseudo zones "
                 "defined in network/input_zone.csv\r\n"
                 % (gw["candidates"], gw["gateways_used"],
                    gw["snapped_zones"], n_pseudo))
        for window in sorted(gw["per_window"]):
            w = gw["per_window"][window]
            fh.write("ei_ie_%s: %d legs, tier1 %d, tier2 %d, tier3 "
                     "%d, unplaced %d, max gateway utilization %.3f, "
                     "%d node-directions over target\r\n"
                     % (window, w["legs"], w["tiers"][1], w["tiers"][2],
                        w["tiers"][3], w["unplaced"],
                        w["max_utilization"], len(w["over_target"])))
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
    log("WARNING: the runner auto-clears its results directory. "
        "The command below uses a fresh name on purpose; don't "
        "point it at results_cal_new or any results you want to "
        "keep.")
    log("internal-fit calibration command (EE=0 baseline):")
    print("python wholerunner_baltimore\\wholerunner.py "
          "--network baltimore --mode calibration "
          "--data-dir %s\\network --dist-dir %s\\demand "
          "--choice-sets-dir %s\\choice_sets "
          "--agents %d --ee-agents 0 --warmup-agents %d "
          "--seed 42 --tests 1 --results-dir results_cal_gateway_v1"
          % (out, out, out, guided, warmup))
    return 0


if __name__ == "__main__":
    sys.exit(main())

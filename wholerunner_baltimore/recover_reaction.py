#!/usr/bin/env python3
"""Recover a failed UE/RT preference-reaction from its kept sandbox.

Dec 21 2026 Baltimore Test 1: UE guidance (21 iterations) and the
reaction tournament (600k agents) both finished, and
preference_reaction.py wrote the tournament winners into
DTALite_Files/input_agent.csv -- but it left each row's
from_origin_node_id/to_destination_node_id at the template values.
DTALite requires those to match the path's first/last nodes and
rejects the whole agent file at load otherwise (exit 0, header-only
output_agent.csv, ~35 s). Guidance outputs were deleted as stale
before that call, so preference_reaction.py cannot simply be rerun.

It does not need to be: input_agent.csv already holds every actual
route. This script, from the kept sandbox alone:
  1. patches endpoint columns in input_agent.csv to match paths
     (original renamed to input_agent_pre_recovery.csv),
  2. writes staging/actual_routes.csv + satisfaction from
     staging/ue_routes.csv vs the actual paths,
  3. runs DTALite.exe once in DTALite_Files (stdout kept in
     dtalite_reaction_recovery.log; outputs verified non-empty
     with data rows),
  4. writes staging/reaction_summary.txt (satisfaction, veh-hours),
  5. collects into <results-dir>/test1/ue via wholerunner's own
     collect_scenario, appending the summary.csv row.

Usage (repo root):
  python wholerunner_baltimore\\recover_reaction.py ^
      --sandbox temp\\run_25108\\t1_ue ^
      --results-dir results_t1_seed42_600k_v3 --seed 42
  --check-only   report endpoint mismatches, change nothing
"""
import argparse
import csv
import os
import subprocess
import sys
import time

BACKGROUND_ID_MIN = 60000000
WARMUP_ID_MIN = 70000000


def fail(msg):
    print("ERROR: %s" % msg, file=sys.stderr)
    sys.exit(1)


def norm(path):
    nodes = [p.strip() for p in (path or "").split(";") if p.strip()]
    return ";".join(nodes) + ";" if nodes else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sandbox", required=True,
                    help="kept job sandbox, e.g. temp\\run_25108\\t1_ue")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--method-dir", default="ue",
                    help="results/test1/<method-dir> (default ue)")
    ap.add_argument("--guidance-csv", default=None,
                    help="default <sandbox>/staging/ue_routes.csv")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-dtalite", action="store_true",
                    help="patch + actual_routes only (testing)")
    args = ap.parse_args()

    sandbox = os.path.abspath(args.sandbox)
    data = os.path.join(sandbox, "DTALite_Files")
    staging = os.path.join(sandbox, "staging")
    guidance_csv = args.guidance_csv or os.path.join(staging,
                                                     "ue_routes.csv")
    input_agent = os.path.join(data, "input_agent.csv")
    for p in (input_agent, guidance_csv,
              os.path.join(staging, "predicted_LinkMOE.csv")):
        if not os.path.isfile(p):
            fail("required file missing: %s" % p)

    guidance = {}
    with open(guidance_csv, newline="") as f:
        for row in csv.DictReader(f):
            guidance[int(float(row["agent_id"]))] = norm(
                row["path_node_sequence"])
    print("guidance routes: %d" % len(guidance))

    # Stream input_agent: count/patch endpoint mismatches, collect
    # actual routes + satisfaction in the same pass.
    tmp = input_agent + ".recovery_tmp"
    n = n_mismatch = n_guided = n_sat = 0
    actual_rows = []
    with open(input_agent, newline="") as fin, \
            open(tmp, "w", newline="") as fout:
        reader = csv.reader(fin)
        header = next(reader, None)
        if header is None:
            fail("empty %s" % input_agent)
        names = [h.strip() for h in header]
        i_id = names.index("agent_id")
        i_from = names.index("from_origin_node_id")
        i_to = names.index("to_destination_node_id")
        i_path = names.index("path_node_sequence")
        writer = csv.writer(fout, lineterminator="\r\n")
        writer.writerow(header)
        for row in reader:
            aid = int(float(row[i_id]))
            path = norm(row[i_path])
            nodes = path.rstrip(";").split(";")
            if len(nodes) < 2:
                fail("agent %d has unusable path %r" % (aid, row[i_path]))
            if row[i_from].strip() != nodes[0] or \
                    row[i_to].strip() != nodes[-1]:
                n_mismatch += 1
                row[i_from], row[i_to] = nodes[0], nodes[-1]
            row[i_path] = path
            writer.writerow(row)
            n += 1
            g = guidance.get(aid, "")
            if aid >= BACKGROUND_ID_MIN or not g:
                actual_rows.append((aid, g, path, ""))
            else:
                sat = 1 if path == g else 0
                n_guided += 1
                n_sat += sat
                actual_rows.append((aid, g, path, str(sat)))
    print("agents: %d, endpoint mismatches patched: %d (%.1f%%)"
          % (n, n_mismatch, 100.0 * n_mismatch / max(n, 1)))
    satisfaction = 100.0 * n_sat / n_guided if n_guided else 0.0
    print("satisfaction: %d / %d = %.2f%%" % (n_sat, n_guided,
                                              satisfaction))
    if args.check_only:
        os.remove(tmp)
        print("check-only: nothing changed")
        return

    backup = os.path.join(data, "input_agent_pre_recovery.csv")
    if not os.path.isfile(backup):
        os.replace(input_agent, backup)
    else:
        os.remove(input_agent)
    os.replace(tmp, input_agent)
    print("patched input_agent.csv (original: %s)" % backup)

    actual_csv = os.path.join(staging, "actual_routes.csv")
    with open(actual_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["agent_id", "guidance_route", "actual_route",
                    "satisfied"])
        w.writerows(actual_rows)
    print("wrote %s" % actual_csv)
    if args.skip_dtalite:
        return

    for name in ("output_agent.csv", "output_link.csv",
                 "output_LinkTDMOE.csv", "Each iteration.csv",
                 "output_LinkMOE.csv"):
        p = os.path.join(data, name)
        if os.path.isfile(p):
            os.remove(p)
    exe = os.path.join(data, "DTALite.exe")
    if not os.path.isfile(exe):
        fail("DTALite.exe not found in %s" % data)
    log_path = os.path.join(data, "dtalite_reaction_recovery.log")
    print("running DTALite (log: %s) ..." % log_path)
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.run([exe], cwd=data, stdin=subprocess.DEVNULL,
                              stdout=lf, stderr=subprocess.STDOUT)
    print("DTALite rc=%d in %.0f s" % (proc.returncode,
                                       time.time() - t0))
    for name in ("output_agent.csv", "output_LinkMOE.csv"):
        p = os.path.join(data, name)
        rows = 0
        if os.path.isfile(p):
            with open(p, newline="") as f:
                rows = sum(1 for _ in f) - 1
        if rows <= 0:
            with open(log_path, errors="replace") as f:
                tail = f.read().strip().splitlines()[-5:]
            fail("%s has %d data rows; DTALite tail:\n%s"
                 % (name, rows, "\n".join(tail)))

    # Vehicle-hours, internal agents only (preference_reaction basis).
    total_min = 0.0
    n_out = n_ee = n_wu = 0
    with open(os.path.join(data, "output_agent.csv"), newline="") as f:
        reader = csv.reader(f)
        names = [h.strip() for h in next(reader)]
        i_id = names.index("agent_id")
        i_tt = names.index("travel_time_in_min")
        for row in reader:
            try:
                aid = int(float(row[i_id]))
                tt = float(row[i_tt])
            except (IndexError, TypeError, ValueError):
                continue
            if aid >= WARMUP_ID_MIN:
                n_wu += 1
            elif aid >= BACKGROUND_ID_MIN:
                n_ee += 1
            else:
                total_min += tt
                n_out += 1
    vh = total_min / 60.0
    per_agent = total_min / n_out if n_out else 0.0
    summary = os.path.join(staging, "reaction_summary.txt")
    with open(summary, "w", newline="") as f:
        f.write("\r\n".join([
            "preference reaction (recovered from kept sandbox; "
            "endpoint columns patched, tournament not rerun)",
            "guidance : %s" % guidance_csv,
            "agents   : %d (endpoint mismatches patched: %d)"
            % (n, n_mismatch),
            "",
            "satisfaction: %d / %d = %.2f%%"
            % (n_sat, n_guided, satisfaction),
            "vehicle-hours (actual run): %.2f" % vh,
            "background completed   : %d warmup + %d EE (frozen; "
            "excluded from satisfaction/vehicle-hours)" % (n_wu, n_ee),
            "per-agent travel time     : %.2f min/agent (n=%d)"
            % (per_agent, n_out),
        ]) + "\r\n")
    print("wrote %s (veh-hours %.2f, n=%d)" % (summary, vh, n_out))

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wholerunner
    job = {"key": "t1-%s" % args.method_dir,
           "out_dir": os.path.join(os.path.abspath(args.results_dir),
                                   "test1", args.method_dir),
           "test": 1, "level": 600000, "method": "ue",
           "started_at": None}
    wholerunner.collect_scenario(job, sandbox,
                                 os.path.abspath(args.results_dir),
                                 args.seed)
    print("collected into %s; summary row appended" % job["out_dir"])


if __name__ == "__main__":
    main()

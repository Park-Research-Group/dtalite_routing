"""agent_generation.py -- Parametric agent generation for Baltimore (v1.2).

Generates the agent file for one run from OD distribution files + counts
+ a seed, instead of sampling agents from a fixed pool file. This is the
Phase 2 agent-creation step: the wholerunner calls generate_agents() once
per demand level (before any simulation runs) and injects the output as
the run's input_agent_initial.csv (plus agent_weights.csv).

Inputs (all in dist_dir unless --data-dir holds them):
  internal_od_distribution.csv
      from_zone_id, to_zone_id, share  (shares sum to 1.0; one row per
      internal OD pair, from the converter's post-drop peak file).
  warmup_od_distribution.csv
      Same columns, from Halbert's warmup file.
  ee_od_distribution.csv
      from_zone_id, to_zone_id, from_node_id, to_node_id, share
      (directed EE pairs, uniform share; the crossing-level pairs).
  internal_departure_profile.csv
      minute, share  (empirical departure histogram, minutes 1020-1079).
  warmup_departure_profile.csv
      minute, share  (empirical departure histogram, minutes 960-1019).
  choice_sets.pkl (in data_dir, the converter's format):
      {(origin_zone, dest_zone): [[node ids], ...]}  (k paths per OD).

Outputs (written to out_agent_csv / out_weights_csv, CRLF):
  input_agent.csv -- the 15 converter columns, in the converter's order:
      agent_id, tour_id, from_zone_id, to_zone_id, from_origin_node_id,
      to_destination_node_id, departure_time_in_min, demand_type, PCE,
      information_type, vehicle_age, path_node_sequence, vehicle_type,
      pricing_type, value_of_time.
  agent_weights.csv -- agent_id, pref (pref = 1..33300 weight-pool index,
      one row per agent, same row order as input_agent.csv).

Agent groups (counts are exact; OD counts match the shares in
expectation, not exactly):
  internal peak  N agents, departures 1020-1079 (empirical profile).
      Agent IDs 1..N. from/to nodes from the chosen path (first/last).
  EE             E agents, departures uniform 1020-1080 (peak hour
                 only -- see EE_WINDOW note below).
      Agent IDs 60,000,001... (Halbert's EE band, >= 60,000,000).
      from/to nodes from the sampled path's first/last nodes (like
      internal/warmup). The EE distribution row's crossing nodes only
      affect sampling weight: a zone pair with more crossings gets a
      larger share of the EE agents; they do NOT set the agent's
      from/to nodes, because DTALite requires from/to to match the
      path's endpoints and the choice set for one (oz, dz) unions
      paths from several crossings.
  warmup         W agents, departures 960-1019 (empirical profile).
      Agent IDs 70,000,001... (Halbert's warmup band, >= 70,000,000).
      from/to nodes from the chosen path (first/last).

Path rule: for each agent, one path is picked uniformly at random
(seeded) among the OD's k choice-set paths, and written as
"n1;n2;...;nK;" (semicolon-joined, trailing semicolon), the format the
pipeline's parse_nodes() expects. ODs with no choice set are dropped
from the distributions before sampling (shares renormalized) and
reported; this matches the converter, which drops agents whose OD has
no choice set. (msa.py / msa_ue.py also have a Dijkstra fallback for
missing ODs, but generation only uses choice-set ODs, so the fallback
should never trigger for generated agents.)

Column defaults (matching the converter's peak-file conventions):
  tour_id = agent_id (one trip per agent); demand_type = 1;
  PCE = 1; information_type = 1; vehicle_age = 0; vehicle_type = 1;
  pricing_type = 0 (no tolling in this model); value_of_time = 10.
These are carried through by the pipeline, not used for routing (the
preference weights in agent_weights.csv drive route choice).

Determinism: one random.Random instance drives everything, seeded from
(seed, level) as seed * 1000003 + level, so each demand level is an
independent draw and the same (seed, level, inputs) reproduces the same
agent file byte-for-byte. RNG call order is fixed: for each group
(internal, EE, warmup, in that order) the OD list is bulk-sampled, then
the departure minutes are bulk-sampled (internal/warmup only), then each
agent in order picks a path, a weight profile, and a departure
fractional part. Do not reorder these calls.

Usage (standalone):
  python agent_generation.py --data-dir baltimore_files_full \
      --dist-dir distributions --n-internal 250000 --n-ee 10000 \
      --n-warmup 250000 --seed 42 --level 250000 \
      --out-agent out/input_agent.csv --out-weights out/agent_weights.csv

Python 3.9 compatible, stdlib only.
"""

import argparse
import csv
import os
import pickle
import random
import sys

WEIGHT_POOL_SIZE = 33300

# Halbert's agent-ID bands (the future frozen-background mechanism
# classifies background agents by these bands).
EE_ID_BASE = 60000000
WARMUP_ID_BASE = 70000000

# Departure windows (minutes since midnight).
INTERNAL_WINDOW = (1020.0, 1080.0)   # 5:00-6:00 PM peak hour
WARMUP_WINDOW = (960.0, 1020.0)      # 4:00-5:00 PM warmup hour
EE_WINDOW = (1020.0, 1080.0)        # EE departs in the peak hour only.
# NOTE: EE used to span 960-1080 (both hours), but the converter
# writes DTASettings with simulation_start_time_in_min=1020 and
# demand_loading_start_time_in_min=1020 (Halbert used 900-1200).
# Agents departing before 1020 are outside the simulation window,
# and DTALite exits early with empty output (Test 2 failed in ~1
# min at the first DTALite call, 43 s in, no LinkMOE). So EE is
# restricted to 1020-1080 until the simulation window is widened
# to 960. The full 960-1080 EE preload (and warmup, which also
# departs 960-1019) needs that window widening as a follow-up.

SHARE_TOL = 1e-6

# The 15 agent columns, in the converter's order. Baltimore writes
# "path_node_sequence" (no leading space), unlike Sioux Falls.
AGENT_COLUMNS = [
    "agent_id", "tour_id", "from_zone_id", "to_zone_id",
    "from_origin_node_id", "to_destination_node_id",
    "departure_time_in_min", "demand_type", "PCE", "information_type",
    "vehicle_age", "path_node_sequence", "vehicle_type", "pricing_type",
    "value_of_time",
]

# Defaults for the columns the pipeline carries through (see module doc).
DEF_DEMAND_TYPE = 1
DEF_PCE = 1
DEF_INFORMATION_TYPE = 1
DEF_VEHICLE_AGE = 0
DEF_VEHICLE_TYPE = 1
DEF_PRICING_TYPE = 0
DEF_VALUE_OF_TIME = 10


def log(msg):
    print("[agent_generation] %s" % msg, flush=True)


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


def read_od_distribution(path):
    """Read from_zone_id, to_zone_id, share. Returns a list of
    (oz, dz, share) sorted by (oz, dz). Raises on a missing file, a
    bad row, or shares that do not sum to 1.0 (within SHARE_TOL)."""
    if not os.path.isfile(path):
        raise FileNotFoundError("OD distribution not found: %s" % path)
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            oz = _parse_int(row.get("from_zone_id"))
            dz = _parse_int(row.get("to_zone_id"))
            share = _parse_float(row.get("share"))
            if oz is None or dz is None or share is None:
                raise ValueError("bad row in %s: %r" % (path, row))
            if share < 0:
                raise ValueError("negative share in %s: %r" % (path, row))
            rows.append((oz, dz, share))
    if not rows:
        raise ValueError("OD distribution is empty: %s" % path)
    total = sum(s for _, _, s in rows)
    if abs(total - 1.0) > SHARE_TOL:
        raise ValueError("OD distribution shares sum to %.12g, not 1.0: %s"
                         % (total, path))
    rows.sort()
    return rows


def read_ee_distribution(path):
    """Read from_zone_id, to_zone_id, from_node_id, to_node_id, share.
    Returns a list of (oz, dz, from_node, to_node, share) sorted by
    (oz, dz, from_node, to_node). Same share-sum check as
    read_od_distribution."""
    if not os.path.isfile(path):
        raise FileNotFoundError("EE distribution not found: %s" % path)
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            oz = _parse_int(row.get("from_zone_id"))
            dz = _parse_int(row.get("to_zone_id"))
            fn = _parse_int(row.get("from_node_id"))
            tn = _parse_int(row.get("to_node_id"))
            share = _parse_float(row.get("share"))
            if None in (oz, dz, fn, tn) or share is None:
                raise ValueError("bad row in %s: %r" % (path, row))
            if share < 0:
                raise ValueError("negative share in %s: %r" % (path, row))
            rows.append((oz, dz, fn, tn, share))
    if not rows:
        raise ValueError("EE distribution is empty: %s" % path)
    total = sum(s for *_, s in rows)
    if abs(total - 1.0) > SHARE_TOL:
        raise ValueError("EE distribution shares sum to %.12g, not 1.0: %s"
                         % (total, path))
    rows.sort()
    return rows


def read_departure_profile(path, expected_range=None):
    """Read minute, share. Returns a list of (minute, share) sorted by
    minute. Minutes are integer bins; shares sum to 1.0. Minutes with
    a zero share are kept (they simply never get sampled).

    expected_range is (lo, hi): when given, every minute with a
    nonzero share must fall in [lo, hi], else ValueError. A stray
    out-of-range minute (e.g. 1080 in the internal profile) would
    otherwise generate departures outside the simulation and reaction
    windows -- the departure cap only keeps them in the same minute,
    it does not move them into the window."""
    if not os.path.isfile(path):
        raise FileNotFoundError("departure profile not found: %s" % path)
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            minute = _parse_int(row.get("minute"))
            share = _parse_float(row.get("share"))
            if minute is None or share is None:
                raise ValueError("bad row in %s: %r" % (path, row))
            if share < 0:
                raise ValueError("negative share in %s: %r" % (path, row))
            rows.append((minute, share))
    if not rows:
        raise ValueError("departure profile is empty: %s" % path)
    if expected_range is not None:
        lo, hi = expected_range
        bad = sorted(m for m, s in rows if s > 0 and not (lo <= m <= hi))
        if bad:
            raise ValueError(
                "departure profile %s has nonzero-share minute(s) "
                "outside the expected range %d-%d: %s"
                % (path, lo, hi, bad[:10]))
    total = sum(s for _, s in rows)
    if abs(total - 1.0) > SHARE_TOL:
        raise ValueError("departure profile shares sum to %.12g, not 1.0: %s"
                         % (total, path))
    rows.sort()
    return rows


def load_choice_sets(path):
    """Load choice_sets.pkl (the converter's format):
    {(origin_zone, dest_zone): [[node ids], ...]}. Returns the dict.
    Raises on a missing file or a malformed pickle.

    Paths with fewer than 2 nodes are dropped, and ODs left with no
    path are dropped: a 1-node path has no link to simulate, and the
    UE loader (scenarios_ue.py) drops 1-node paths while the reaction
    loader used to keep them, which misaligned the route indices
    between the two phases. The agent generator must never sample a
    1-node or empty path (rng.choice on an empty path raised
    IndexError)."""
    if not os.path.isfile(path):
        raise FileNotFoundError("choice set not found: %s" % path)
    with open(path, "rb") as fh:
        choice = pickle.load(fh)
    if not isinstance(choice, dict) or not choice:
        raise ValueError("choice set is empty or malformed: %s" % path)
    n_bad_paths = 0
    n_bad_ods = 0
    cleaned = {}
    for od, paths in choice.items():
        kept = [p for p in paths if p and len(p) >= 2]
        n_bad_paths += len(paths) - len(kept)
        if not kept:
            n_bad_ods += 1
            continue
        cleaned[od] = kept
    if n_bad_paths:
        log("choice set: dropped %d path(s) with fewer than 2 nodes "
            "(%d OD(s) left with no path and dropped)"
            % (n_bad_paths, n_bad_ods))
    if not cleaned:
        raise ValueError("choice set has no usable (>= 2-node) paths: %s"
                         % path)
    return cleaned


def _filter_to_choice_set(dist, choice, label):
    """Drop distribution rows whose OD has no choice set, then
    renormalize the surviving shares to sum to 1.0. Returns
    (filtered_rows, n_dropped). A row is kept only if its OD is in
    `choice` and has at least one non-empty path. Raises if nothing
    survives (the caller cannot generate agents for that group)."""
    kept = []
    dropped = 0
    for row in dist:
        od = (row[0], row[1])
        paths = choice.get(od)
        # A path counts only if it has at least 2 nodes: empty and
        # 1-node paths are dropped by load_choice_sets, but this check
        # also guards a choice set loaded by another path.
        if not paths or not any(p and len(p) >= 2 for p in paths):
            dropped += 1
            continue
        kept.append(row)
    if not kept:
        raise ValueError(
            "%s distribution: all %d OD pairs lack a choice set "
            "(nothing to generate from); check that the distribution "
            "ODs exist in choice_sets.pkl" % (label, len(dist)))
    total = sum(r[-1] for r in kept)
    if total <= 0:
        raise ValueError("%s distribution: surviving shares sum to %g"
                         % (label, total))
    renorm = [(r[:-1] + (r[-1] / total,)) for r in kept]
    if dropped:
        log("%s: dropped %d OD pair(s) with no choice set "
            "(%d kept, shares renormalized)"
            % (label, dropped, len(kept)))
    return renorm, dropped


def _derive_rng(seed, level):
    """One Random instance for the whole generation, seeded from
    (seed, level) so each demand level is an independent draw and the
    same (seed, level, inputs) reproduces the same output exactly."""
    return random.Random(int(seed) * 1000003 + int(level))


def _path_string(nodes):
    """Node list -> "n1;n2;...;nK;" (the pipeline's path format)."""
    return ";".join(str(int(n)) for n in nodes) + ";"


def _generate_group(rng, units, shares, n, choice, dep_minutes, dep_shares,
                    id_base, use_unit_nodes=False, window=None):
    """Generate n agents for one group. Returns a list of agent rows
    (dicts keyed by AGENT_COLUMNS) plus the matching weight prefs.

    units: the sampling units for this group. For internal/warmup a
        unit is an OD pair (oz, dz); for EE a unit is a full row
        (oz, dz, from_node, to_node). The per-crossing units only
        affect sampling weight: a zone pair with two crossings gets
        twice the share of a pair with one. They do NOT keep crossings
        distinct in the output -- from/to nodes always come from the
        sampled path's endpoints (use_unit_nodes must stay False), and
        the choice set is looked up by (oz, dz) = unit[:2].
    shares: the (renormalized) share for each unit.
    dep_minutes/dep_shares: the empirical departure profile, or None
        for uniform EE departures over `window`.
    id_base: agent IDs are id_base + 1 .. id_base + n (0 for internal,
        so internal IDs are 1..N).
    use_unit_nodes: when True, the agent's from/to node IDs come
        from the unit's node pair, not from the chosen path. This must
        stay False: DTALite requires an agent's from/to nodes to match
        its path's first/last nodes, and the EE choice set for one
        (oz, dz) unions paths from several crossings, so a sampled
        path may start/end at a different crossing than the unit's
        nodes. Using the unit nodes made DTALite reject the agent
        file at load (Test 2 failed in ~1 min at the first DTALite
        call). Path endpoints are always used now.
    window: (lo, hi) for uniform EE departures; ignored when a profile
        is given.

    RNG call order (fixed, do not reorder): bulk unit sample, bulk
    departure-minute sample (profile groups only), then per agent in
    order: path choice, weight profile, departure fractional part
    (profile groups) or full uniform departure (EE).
    """
    if n == 0:
        return [], []
    sampled_units = rng.choices(units, weights=shares, k=n)
    if dep_minutes is not None:
        sampled_minutes = rng.choices(dep_minutes, weights=dep_shares, k=n)
    else:
        sampled_minutes = None
    # Cap departures so DTALite's 2-decimal output can never round one up
    # to the window's exclusive upper bound (e.g. 1080.00). A departure of
    # 1079.999 rounds to 1080.00 in output_agent.csv, and
    # preference_reaction rejects it (floor(1080.00) = 1080 is outside
    # 1020-1079), which failed the first 250k calibration run. The cap
    # keeps the departure in the same minute.
    if dep_minutes is not None:
        dep_cap = float(max(dep_minutes)) + 0.99
    else:
        dep_cap = window[1] - 0.01
    rows = []
    prefs = []
    for i in range(n):
        unit = sampled_units[i]
        od = (unit[0], unit[1])
        paths = choice[od]
        path = rng.choice(paths)
        pref = rng.randint(1, WEIGHT_POOL_SIZE)
        if sampled_minutes is not None:
            dep = float(sampled_minutes[i]) + rng.random()
        else:
            lo, hi = window
            dep = lo + rng.random() * (hi - lo)
        if dep > dep_cap:
            dep = dep_cap
        if use_unit_nodes:
            from_node, to_node = int(unit[2]), int(unit[3])
        else:
            from_node, to_node = int(path[0]), int(path[-1])
        agent_id = id_base + i + 1
        rows.append({
            "agent_id": agent_id,
            "tour_id": agent_id,
            "from_zone_id": od[0],
            "to_zone_id": od[1],
            "from_origin_node_id": from_node,
            "to_destination_node_id": to_node,
            "departure_time_in_min": dep,
            "demand_type": DEF_DEMAND_TYPE,
            "PCE": DEF_PCE,
            "information_type": DEF_INFORMATION_TYPE,
            "vehicle_age": DEF_VEHICLE_AGE,
            "path_node_sequence": _path_string(path),
            "vehicle_type": DEF_VEHICLE_TYPE,
            "pricing_type": DEF_PRICING_TYPE,
            "value_of_time": DEF_VALUE_OF_TIME,
        })
        prefs.append(pref)
    return rows, prefs


def generate_agents(data_dir, dist_dir, n_internal, n_ee, n_warmup,
                    seed, level, out_agent_csv, out_weights_csv):
    """Generate the agent + weights files for one demand level.

    data_dir: folder with choice_sets.pkl.
    dist_dir: folder with the five distribution/profile CSVs.
    n_internal / n_ee / n_warmup: exact agent counts per group
        (any may be 0 except that at least one group must be > 0).
    seed, level: drive the single RNG (see _derive_rng).
    out_agent_csv / out_weights_csv: output paths (CRLF).

    Returns a stats dict: counts per group, OD pairs kept/dropped per
    group, and the departure windows actually used. Raises
    FileNotFoundError / ValueError with a clear message on any bad
    input; writes nothing on failure (outputs are written only after
    all groups generate successfully).
    """
    for name, val in (("n_internal", n_internal), ("n_ee", n_ee),
                      ("n_warmup", n_warmup)):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError("%s must be a non-negative integer, got %r"
                             % (name, val))
    if n_internal + n_ee + n_warmup == 0:
        raise ValueError("at least one agent group must be non-zero")
    choice = load_choice_sets(os.path.join(data_dir, "choice_sets.pkl"))
    rng = _derive_rng(seed, level)
    stats = {"level": int(level), "seed": int(seed),
             "choice_set_ods": len(choice)}
    all_rows = []
    all_prefs = []

    # --- internal peak (1020-1079, empirical profile) ---
    if n_internal > 0:
        dist = read_od_distribution(
            os.path.join(dist_dir, "internal_od_distribution.csv"))
        prof = read_departure_profile(
            os.path.join(dist_dir, "internal_departure_profile.csv"),
            expected_range=(1020, 1079))
        dist, dropped = _filter_to_choice_set(dist, choice, "internal")
        units = [(o, d) for o, d, _ in dist]
        shares = [s for _, _, s in dist]
        minutes = [m for m, _ in prof]
        mshares = [s for _, s in prof]
        rows, prefs = _generate_group(
            rng, units, shares, n_internal, choice, minutes, mshares,
            id_base=0)
        all_rows.extend(rows)
        all_prefs.extend(prefs)
        stats["internal"] = {"n": n_internal, "ods_kept": len(dist),
                             "ods_dropped": dropped}
        log("internal: %d agents, %d OD pairs (%d dropped, no choice set)"
            % (n_internal, len(dist), dropped))
    else:
        stats["internal"] = {"n": 0, "ods_kept": 0, "ods_dropped": 0}

    # --- EE (1020-1080, uniform departures; peak hour only) ---
    if n_ee > 0:
        dist = read_ee_distribution(
            os.path.join(dist_dir, "ee_od_distribution.csv"))
        dist, dropped = _filter_to_choice_set(dist, choice, "EE")
        units = [(o, d, fn, tn) for o, d, fn, tn, _ in dist]
        shares = [s for *_, s in dist]
        rows, prefs = _generate_group(
            rng, units, shares, n_ee, choice, None, None,
            id_base=EE_ID_BASE, use_unit_nodes=False, window=EE_WINDOW)
        all_rows.extend(rows)
        all_prefs.extend(prefs)
        stats["ee"] = {"n": n_ee, "ods_kept": len(dist),
                       "ods_dropped": dropped}
        log("EE: %d agents, %d directed OD pairs (%d dropped, "
            "no choice set)" % (n_ee, len(dist), dropped))
    else:
        stats["ee"] = {"n": 0, "ods_kept": 0, "ods_dropped": 0}

    # --- warmup (960-1019, empirical profile) ---
    if n_warmup > 0:
        dist = read_od_distribution(
            os.path.join(dist_dir, "warmup_od_distribution.csv"))
        prof = read_departure_profile(
            os.path.join(dist_dir, "warmup_departure_profile.csv"),
            expected_range=(960, 1019))
        dist, dropped = _filter_to_choice_set(dist, choice, "warmup")
        units = [(o, d) for o, d, _ in dist]
        shares = [s for _, _, s in dist]
        minutes = [m for m, _ in prof]
        mshares = [s for _, s in prof]
        rows, prefs = _generate_group(
            rng, units, shares, n_warmup, choice, minutes, mshares,
            id_base=WARMUP_ID_BASE)
        all_rows.extend(rows)
        all_prefs.extend(prefs)
        stats["warmup"] = {"n": n_warmup, "ods_kept": len(dist),
                           "ods_dropped": dropped}
        log("warmup: %d agents, %d OD pairs (%d dropped, no choice set)"
            % (n_warmup, len(dist), dropped))
    else:
        stats["warmup"] = {"n": 0, "ods_kept": 0, "ods_dropped": 0}

    # --- write outputs (only after all groups generated) ---
    for path in (out_agent_csv, out_weights_csv):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    with open(out_agent_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=AGENT_COLUMNS,
                           lineterminator="\r\n")
        w.writeheader()
        for r in all_rows:
            out = dict(r)
            out["departure_time_in_min"] = "%.6f" % r["departure_time_in_min"]
            w.writerow(out)
    with open(out_weights_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["agent_id", "pref"])
        for r, pref in zip(all_rows, all_prefs):
            w.writerow([r["agent_id"], pref])
    stats["total"] = len(all_rows)
    log("wrote %s (%d agents) and %s"
        % (out_agent_csv, len(all_rows), out_weights_csv))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Generate Baltimore agents parametrically from OD "
                    "distributions (see module docstring).")
    ap.add_argument("--data-dir", required=True,
                    help="folder with choice_sets.pkl")
    ap.add_argument("--dist-dir", required=True,
                    help="folder with the five distribution/profile CSVs")
    ap.add_argument("--n-internal", type=int, default=0,
                    help="internal peak agents (departures 1020-1079)")
    ap.add_argument("--n-ee", type=int, default=0,
                    help="EE agents (departures uniform 1020-1080)")
    ap.add_argument("--n-warmup", type=int, default=0,
                    help="warmup agents (departures 960-1019)")
    ap.add_argument("--seed", type=int, default=42,
                    help="run seed (drives all randomness)")
    ap.add_argument("--level", type=int, default=0,
                    help="demand level, combined with --seed to derive "
                         "the per-level RNG (default: 0)")
    ap.add_argument("--out-agent", required=True,
                    help="output input_agent.csv path")
    ap.add_argument("--out-weights", required=True,
                    help="output agent_weights.csv path")
    args = ap.parse_args(argv)
    try:
        stats = generate_agents(
            args.data_dir, args.dist_dir, args.n_internal, args.n_ee,
            args.n_warmup, args.seed, args.level,
            args.out_agent, args.out_weights)
    except (FileNotFoundError, ValueError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    print("Generated %(total)d agents (internal %(internal)d, EE "
          "%(ee)d, warmup %(warmup)d) seed=%(seed)d level=%(level)d"
          % {"total": stats["total"],
             "internal": stats["internal"]["n"],
             "ee": stats["ee"]["n"],
             "warmup": stats["warmup"]["n"],
             "seed": stats["seed"], "level": stats["level"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())

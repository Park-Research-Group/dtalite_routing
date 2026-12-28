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
      Used for the internal and warmup groups only.
  ee_choice_sets.pkl (same format; searched in data_dir, dist_dir,
      and ../choice_sets relative to each, or given explicitly via
      ee_choice_sets_path / --ee-choice-sets):
      EE routes keyed by (origin_zone, dest_zone). Required when
      n_ee > 0: EE pairs are filtered and generated against this
      file, never against the internal choice_sets.pkl (the rebuild
      writes EE routes only here, so filtering EE against the
      internal pickle dropped every EE pair).

Outputs (written to out_agent_csv / out_weights_csv, CRLF):
  input_agent.csv -- the 15 converter columns, in the converter's order:
      agent_id, tour_id, from_zone_id, to_zone_id, from_origin_node_id,
      to_destination_node_id, departure_time_in_min, demand_type, PCE,
      information_type, vehicle_age, path_node_sequence, vehicle_type,
      pricing_type, value_of_time.
  agent_weights.csv -- agent_id, pref (pref = 1..33300 weight-pool index,
      one row per agent, same row order as input_agent.csv).

Agent groups (counts are exact, except that the opt-in
still-en-route filter writes only part of the warmup group -- see
WARMUP_BUFFER_DEFAULT_MIN; OD counts match the shares in
expectation, not exactly):
  internal peak  N agents, departures 1020-1079 (empirical profile).
      Agent IDs 1..N. from/to nodes from the chosen path (first/last).
  EE             E agents, departures uniform over the EE window:
                 900-1080 when warmup agents were requested (even
                 if the still-en-route filter later drops them all)
                 or ee_window_widened=True, else 1020-1080 peak hour
                 only (see EE_WINDOW note).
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
import math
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
EE_WINDOW = (1020.0, 1080.0)        # EE peak-hour-only window.
EE_WINDOW_WIDENED = (900.0, 1080.0)  # EE preload + warmup + peak (v3).
# EE conceptually spans 900-1080 (both hours). It was restricted to
# 1020-1080 while DTASettings started the simulation at 1020, because
# agents departing before the window start made DTALite exit early
# with empty output (Test 2). generate_agents uses
# EE_WINDOW_WIDENED when warmup agents were requested (n_warmup > 0;
# or when ee_window_widened=True is passed explicitly) and the
# peak-hour EE_WINDOW otherwise. "Requested" matters once the
# still-en-route filter below is on: the filter can drop every
# warmup agent, but the EE departures were still drawn over
# 900-1080, so the runner keys its sandbox widening off the same
# fact -- it widens the simulation and demand-loading windows to
# 960 whenever warmup agents were actually written OR EE agents
# were generated alongside a nonzero warmup request (see
# wholerunner._level_needs_960_window). Callers that widen the
# window by other means must pass ee_window_widened=True; callers
# that must keep EE in the peak hour despite warmup pass False.

SHARE_TOL = 1e-6

# Dropped-demand fail threshold (fixB certain): above this share of a
# group's demand mass lacking a choice set, generation refuses rather
# than silently renormalizing the survivors up. 0.1% matches the old
# warning threshold; observed Baltimore drops are ~0.001%.
DROPPED_SHARE_FAIL = 0.001

# Still-en-route warmup filter (opt-in, default off). When enabled,
# the full warmup group is generated first -- same RNG calls, so the
# kept agents are an exact subset of the unfiltered run at the same
# seed -- and only agents predicted to still be traveling at minute
# 1020 are written: departure + free-flow route time + buffer > 1020.
#
# Free flow is a weak predictor here, and no single buffer fixes
# that. In the Dec 16 full-demand calibration (834,185 peak +
# 940,620 warmup agents), 366,585 warmup agents (39.0%) were still
# traveling after 17:00; warmup travel time had median 11.5 min but
# mean 56.1 and p95 261.9, volume-weighted link travel time was
# 3.877x free flow, and 1,534 links ran over 3x free flow. The
# congestion is localized gridlock, not a uniform slowdown: the
# typical warmup trip is over in minutes while a minority sit in
# queues for hours. So any buffer trades the two errors off against
# each other -- a bigger buffer keeps more late short trips that would
# have finished before 17:00, a smaller one drops more early trips
# that would have been trapped in a queue past 17:00 (the agents
# that actually load the peak hour, so dropping them is the more
# consequential error). Removing finished trips also leaves the
# 16:00 network somewhat emptier than the unfiltered run, which
# shifts realized travel times down a little on top of all that.
# The buffer therefore has to be scored against a finished run
# (predicted vs. actually still en route at 1020) rather than
# derived from an average delay figure; the 10-minute default is a
# provisional starting point for that scoring, not a generous
# allowance. Pass --warmup-buffer-min once the scoring picks a value.
WARMUP_BUFFER_DEFAULT_MIN = 10.0

# Agents whose route contains a link missing from input_link.csv are
# always kept -- dropping an agent whose route time we don't know
# would be the wrong direction to err in. But that rule turns a
# mismatched link file into a filter that quietly keeps everyone:
# routes contain many links, so even a small share of wrong or
# missing links makes most routes "unknown". The standard layout
# builds choice sets from the same network, so unknowns should be
# essentially zero. Warn above 1% of generated warmup agents and
# refuse to generate above 5%: unknown agents are kept
# unconditionally, and against a true still-en-route share around
# 39% (Dec 16 calibration), 5% unknown could inflate the kept
# warmup by roughly an eighth if most of them had actually finished
# -- material for a reduced run, and far more likely to mean a wrong
# input_link.csv than a legitimate gap in the network table.
WARMUP_UNKNOWN_WARN_SHARE = 0.01
WARMUP_UNKNOWN_FAIL_SHARE = 0.05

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
    merged = {}
    n_rows = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            oz = _parse_int(row.get("from_zone_id"))
            dz = _parse_int(row.get("to_zone_id"))
            share = _parse_float(row.get("share"))
            if oz is None or dz is None or share is None:
                raise ValueError("bad row in %s: %r" % (path, row))
            if not math.isfinite(share):
                raise ValueError("non-finite share in %s: %r" % (path, row))
            if share < 0:
                raise ValueError("negative share in %s: %r" % (path, row))
            # Merge duplicate (oz, dz) rows by summing shares: sampling
            # was unaffected, but kept/dropped pair counts in the logs
            # counted rows, not pairs, and were misleading.
            merged[(oz, dz)] = merged.get((oz, dz), 0.0) + share
            n_rows += 1
    if not merged:
        raise ValueError("OD distribution is empty: %s" % path)
    if n_rows > len(merged):
        log("OD distribution %s: merged %d duplicate row(s) into %d "
            "OD pair(s)" % (path, n_rows - len(merged), len(merged)))
    rows = [(oz, dz, share) for (oz, dz), share in merged.items()]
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
            if not math.isfinite(share):
                raise ValueError("non-finite share in %s: %r" % (path, row))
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
            if not math.isfinite(share):
                raise ValueError("non-finite share in %s: %r" % (path, row))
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


def _find_ee_choice_sets(data_dir, dist_dir, explicit_path=None):
    """Locate ee_choice_sets.pkl. Search order: explicit path, then
    data_dir, dist_dir, and ../choice_sets relative to each (the
    rebuild layout is baltimore_files/{network,demand,choice_sets},
    and the runner passes data_dir=.../network, dist_dir=.../demand,
    so ../choice_sets from either finds it). Returns the path or
    None."""
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    for base in (data_dir, dist_dir):
        if base:
            candidates.append(os.path.join(base, "ee_choice_sets.pkl"))
            candidates.append(os.path.join(
                os.path.dirname(os.path.abspath(base)), "choice_sets",
                "ee_choice_sets.pkl"))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def _filter_to_choice_set(dist, choice, label):
    """Drop distribution rows whose OD has no choice set, then
    renormalize the surviving shares to sum to 1.0. Returns
    (filtered_rows, n_dropped, dropped_share), where dropped_share
    is the fraction of the group's demand mass dropped (and thus
    redistributed onto surviving pairs by renormalization). A row is
    kept only if its OD is in `choice` and has at least one
    non-empty path. Raises if nothing survives (the caller cannot
    generate agents for that group)."""
    kept = []
    dropped = 0
    dropped_share = 0.0
    for row in dist:
        od = (row[0], row[1])
        paths = choice.get(od)
        # A path counts only if it has at least 2 nodes: empty and
        # 1-node paths are dropped by load_choice_sets, but this check
        # also guards a choice set loaded by another path.
        if not paths or not any(p and len(p) >= 2 for p in paths):
            dropped += 1
            dropped_share += row[-1]
            continue
        kept.append(row)
    if not kept:
        raise ValueError(
            "%s distribution: all %d OD pairs lack a choice set "
            "(nothing to generate from); check that the distribution "
            "ODs exist in choice_sets.pkl" % (label, len(dist)))
    total = sum(r[-1] for r in kept)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("%s distribution: surviving shares sum to %g"
                         % (label, total))
    renorm = [(r[:-1] + (r[-1] / total,)) for r in kept]
    if dropped:
        # Always report the dropped demand mass, not just the pair
        # count: a few heavy dropped pairs silently shift real demand
        # onto surviving pairs. Warn loudly above 0.1% of the group.
        log("%s: dropped %d OD pair(s) with no choice set "
            "(%d kept, %.4f%% of demand dropped and redistributed, "
            "shares renormalized)"
            % (label, dropped, len(kept), 100.0 * dropped_share))
        if not math.isfinite(dropped_share):
            raise ValueError(
                "%s dropped demand share is non-finite (%r); a share "
                "in the distribution is NaN/inf" % (label, dropped_share))
        if dropped_share > DROPPED_SHARE_FAIL:
            raise ValueError(
                "%s dropped demand share %.4f%% exceeds the %.4f%% "
                "fail threshold; refusing to renormalize the surviving "
                "OD pairs up over missing choice sets"
                % (label, 100.0 * dropped_share,
                   100.0 * DROPPED_SHARE_FAIL))
    return renorm, dropped, dropped_share


def _derive_rng(seed, level):
    """One Random instance for the whole generation, seeded from
    (seed, level) so each demand level is an independent draw and the
    same (seed, level, inputs) reproduces the same output exactly."""
    return random.Random(int(seed) * 1000003 + int(level))


# Path-string cache keyed by id(path). Choice-set slot duplicates are
# the same list objects from the pickle, so most agents hit the cache
# instead of re-joining. The path object itself is kept in the value
# so its id cannot be reused by a different list while cached. Paths
# are never mutated after load_choice_sets, so the cached string is
# always the string _path_string would rebuild.
_PATH_STRING_CACHE = {}


def _path_string(nodes):
    """Node list -> "n1;n2;...;nK;" (the pipeline's path format)."""
    key = id(nodes)
    hit = _PATH_STRING_CACHE.get(key)
    if hit is not None and hit[0] is nodes:
        return hit[1]
    text = ";".join(str(int(n)) for n in nodes) + ";"
    _PATH_STRING_CACHE[key] = (nodes, text)
    return text


def _find_input_link(data_dir, dist_dir, network_dir=None):
    """Locate input_link.csv for free-flow route times.

    An explicit network_dir is authoritative: the file must be in
    that folder, and anything else raises FileNotFoundError rather
    than falling back. The runner always passes its data dir here
    (preflight already requires input_link.csv there), so a miss
    means the caller pointed at the wrong build, and quietly picking
    up ../network beside the choice sets could filter against a
    different network than the one about to be simulated. Only when
    no network_dir was given do we search: data_dir is often the
    choice-sets folder, so try data_dir, dist_dir, and ../network
    relative to each. Returns the path, or None if the search found
    nothing."""
    if network_dir:
        path = os.path.join(network_dir, "input_link.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "input_link.csv not found in the explicit network "
                "directory %s (expected %s). Refusing to fall back "
                "to a link file beside the choice sets or "
                "distributions, which could be a different network "
                "build than the one being simulated; fix "
                "network_dir / --network-dir." % (network_dir, path))
        return path
    candidates = []
    for base in (data_dir, dist_dir):
        if base:
            candidates.append(os.path.join(base, "input_link.csv"))
            candidates.append(os.path.join(
                os.path.dirname(os.path.abspath(base)), "network",
                "input_link.csv"))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def _load_free_flow_times(path):
    """input_link.csv -> {(u, v): free-flow minutes}, first row wins
    for duplicate pairs, matching scenarios_ue.load_network_baltimore
    (including the length/free_speed fallback when free_flow_time is
    blank)."""
    freeflow = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                u = int(float(row["from_node_id"]))
                v = int(float(row["to_node_id"]))
                raw = row.get("free_flow_time")
                fft = (float(raw) if raw else
                       float(row["length"]) / float(row["free_speed"]) * 60.0)
            except (ValueError, TypeError, KeyError, ZeroDivisionError):
                continue
            if fft > 0 and (u, v) not in freeflow:
                freeflow[(u, v)] = fft
    if not freeflow:
        raise ValueError("no usable free-flow link times in %s" % path)
    return freeflow


def _route_free_flow_min(path, freeflow, cache):
    """Free-flow minutes for one node path, or None if any link is
    missing from the network table. Cached per distinct path object
    (choice-set duplicates are the same list objects); the path is
    kept in the cache value so its id cannot be reused."""
    hit = cache.get(id(path))
    if hit is not None and hit[0] is path:
        return hit[1]
    total = 0.0
    for a, b in zip(path, path[1:]):
        t = freeflow.get((int(a), int(b)))
        if t is None:
            total = None
            break
        total += t
    cache[id(path)] = (path, total)
    return total


def _filter_warmup_enroute(rows, prefs, paths, freeflow, buffer_min):
    """Keep warmup agents with departure + free-flow route time +
    buffer_min > 1020 (plus any whose route time is unknown).
    Returns (rows, prefs, n_unknown_kept). Row order and IDs are
    untouched, so the result is a subset of the unfiltered group."""
    dep_col = AGENT_COLUMNS.index("departure_time_in_min")
    cache = {}
    kept_rows, kept_prefs = [], []
    n_unknown = 0
    for row, pref, path in zip(rows, prefs, paths):
        ff = _route_free_flow_min(path, freeflow, cache)
        if ff is None:
            n_unknown += 1
        elif row[dep_col] + ff + buffer_min <= INTERNAL_WINDOW[0]:
            continue
        kept_rows.append(row)
        kept_prefs.append(pref)
    return kept_rows, kept_prefs, n_unknown


def _generate_group(rng, units, shares, n, choice, dep_minutes, dep_shares,
                    id_base, use_unit_nodes=False, window=None, return_paths=False):
    """Generate n agents for one group. Returns a list of agent rows
    (tuples in AGENT_COLUMNS order) plus the matching weight prefs.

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
        return ([], [], []) if return_paths else ([], [])
    # ID-band assert (fixB certain): ids are id_base+1..id_base+n and
    # must stay inside one Halbert band (internal <60M, EE 60-70M,
    # warmup >=70M), or downstream band classification misfiles them.
    _band_hi = (EE_ID_BASE if id_base < EE_ID_BASE
                else WARMUP_ID_BASE if id_base < WARMUP_ID_BASE
                else None)
    if _band_hi is not None and id_base + n >= _band_hi:
        raise ValueError(
            "id_base %d with n=%d crosses the %d ID-band boundary"
            % (id_base, n, _band_hi))
    if id_base not in (0, EE_ID_BASE, WARMUP_ID_BASE):
        raise ValueError("id_base %r is not a Halbert band base" % (id_base,))
    if not all(math.isfinite(sh) and sh >= 0 for sh in shares):
        raise ValueError("sampling shares contain NaN/inf/negative values")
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
    collected_paths = [] if return_paths else None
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
        if from_node < 1 or to_node < 1:
            raise ValueError(
                "agent %d path endpoints (%r, %r) are not >= 1"
                % (agent_id, from_node, to_node))
        if not 1 <= pref <= WEIGHT_POOL_SIZE:
            raise ValueError("agent %d pref %r outside 1..%d"
                             % (agent_id, pref, WEIGHT_POOL_SIZE))
        rows.append((
            agent_id, agent_id, od[0], od[1], from_node, to_node,
            dep, DEF_DEMAND_TYPE, DEF_PCE, DEF_INFORMATION_TYPE,
            DEF_VEHICLE_AGE, _path_string(path), DEF_VEHICLE_TYPE,
            DEF_PRICING_TYPE, DEF_VALUE_OF_TIME,
        ))
        prefs.append(pref)
        if return_paths:
            collected_paths.append(path)
    return (rows, prefs, collected_paths) if return_paths else (rows, prefs)


def generate_agents(data_dir, dist_dir, n_internal, n_ee, n_warmup,
                    seed, level, out_agent_csv, out_weights_csv,
                    ee_choice_sets_path=None, ee_window_widened=None,
                    warmup_enroute_only=False,
                    warmup_buffer_min=WARMUP_BUFFER_DEFAULT_MIN,
                    network_dir=None):
    """Generate the agent + weights files for one demand level.

    data_dir: folder with choice_sets.pkl.
    dist_dir: folder with the five distribution/profile CSVs.
    n_internal / n_ee / n_warmup: exact agent counts per group
        (any may be 0 except that at least one group must be > 0).
    seed, level: drive the single RNG (see _derive_rng).
    out_agent_csv / out_weights_csv: output paths (CRLF).
    ee_choice_sets_path: explicit ee_choice_sets.pkl path. When None,
        the file is searched next to data_dir/dist_dir (see
        _find_ee_choice_sets). Required when n_ee > 0; EE pairs are
        never filtered against the internal choice_sets.pkl.
    ee_window_widened: True -> EE departures uniform 900-1080;
        False -> uniform 1020-1080; None (default) -> widened iff
        warmup was requested (n_warmup > 0). The runner keys its
        sandbox widening off the same fact, so the simulation window
        still starts at 900 even when the still-en-route filter
        drops every warmup agent but widened EE departures remain.

    warmup_enroute_only: when True, generate the full warmup group
        (identical RNG calls) and then write only agents predicted
        to still be traveling at minute 1020, i.e. departure +
        free-flow route time + warmup_buffer_min > 1020. Kept agents
        keep their IDs and order, so they are an exact subset of the
        unfiltered run at the same seed. Default False, which leaves
        both output files byte-identical to before this option
        existed. stats["warmup"]["n"] is the count actually written;
        "n_generated" and "n_dropped_enroute" carry the rest.
    network_dir: folder with input_link.csv for free-flow times.
        When given, the file must be there -- no fallback search, so
        a wrong folder fails loudly instead of filtering against a
        different network build. When None, searched next to
        data_dir/dist_dir (see _find_input_link). Only read when the
        filter is on. Generation also refuses to proceed when more
        than WARMUP_UNKNOWN_FAIL_SHARE of warmup routes contain a
        link missing from that file, which in practice means the
        link file doesn't match the choice sets.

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
    # isfinite first: nan < 0 is False, and both nan and inf make
    # every departure + free flow + buffer comparison keep the
    # agent, so the filter would silently do nothing while the log
    # and manifest claimed it ran.
    if not math.isfinite(warmup_buffer_min) or warmup_buffer_min < 0:
        raise ValueError("warmup_buffer_min must be finite and >= 0, "
                         "got %r" % (warmup_buffer_min,))
    if n_internal + n_ee + n_warmup == 0:
        raise ValueError("at least one agent group must be non-zero")
    if warmup_enroute_only and n_warmup == 0:
        log("WARNING: the still-en-route warmup filter is on but "
            "n_warmup is 0, so it has nothing to filter at this "
            "level")
    choice = load_choice_sets(os.path.join(data_dir, "choice_sets.pkl"))
    rng = _derive_rng(seed, level)
    stats = {"level": int(level), "seed": int(seed),
             "choice_set_ods": len(choice)}
    total = 0
    # Stream each group to temp files as it generates (1.77M dict rows
    # in RAM was several GB); rename into place only after every group
    # succeeds, preserving the writes-nothing-on-failure contract.
    for path in (out_agent_csv, out_weights_csv):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    tmp_agent = out_agent_csv + ".tmp"
    tmp_weights = out_weights_csv + ".tmp"
    agent_fh = open(tmp_agent, "w", newline="", encoding="utf-8")
    weights_fh = open(tmp_weights, "w", newline="", encoding="utf-8")
    agent_w = csv.writer(agent_fh, lineterminator="\r\n")
    weights_w = csv.writer(weights_fh, lineterminator="\r\n")
    agent_w.writerow(AGENT_COLUMNS)
    weights_w.writerow(["agent_id", "pref"])
    dep_col = AGENT_COLUMNS.index("departure_time_in_min")

    def _write_group(rows, prefs):
        for r, pref in zip(rows, prefs):
            agent_w.writerow(
                r[:dep_col] + ("%.6f" % r[dep_col],) + r[dep_col + 1:])
            weights_w.writerow([r[0], pref])
        return len(rows)

    try:

        # --- internal peak (1020-1079, empirical profile) ---
        if n_internal > 0:
            dist = read_od_distribution(
                os.path.join(dist_dir, "internal_od_distribution.csv"))
            prof = read_departure_profile(
                os.path.join(dist_dir, "internal_departure_profile.csv"),
                expected_range=(1020, 1079))
            dist, dropped, dropped_share = _filter_to_choice_set(
                dist, choice, "internal")
            units = [(o, d) for o, d, _ in dist]
            shares = [s for _, _, s in dist]
            minutes = [m for m, _ in prof]
            mshares = [s for _, s in prof]
            rows, prefs = _generate_group(
                rng, units, shares, n_internal, choice, minutes, mshares,
                id_base=0)
            total += _write_group(rows, prefs)
            stats["internal"] = {"n": n_internal, "ods_kept": len(dist),
                                 "ods_dropped": dropped,
                                 "dropped_share": dropped_share}
            log("internal: %d agents, %d OD pairs (%d dropped, no choice set)"
                % (n_internal, len(dist), dropped))
        else:
            stats["internal"] = {"n": 0, "ods_kept": 0, "ods_dropped": 0,
                           "dropped_share": 0.0}

        # --- EE (uniform departures; window per ee_window_widened) ---
        if n_ee > 0:
            ee_path = _find_ee_choice_sets(data_dir, dist_dir,
                                           ee_choice_sets_path)
            if ee_path is None:
                raise FileNotFoundError(
                    "EE choice set not found (n_ee=%d): looked for "
                    "ee_choice_sets.pkl in %s, %s, and ../choice_sets "
                    "relative to each. EE routes live only in "
                    "ee_choice_sets.pkl; refusing to filter EE pairs "
                    "against the internal choice_sets.pkl, which drops "
                    "every EE pair. Pass ee_choice_sets_path / "
                    "--ee-choice-sets if it lives elsewhere."
                    % (n_ee, data_dir, dist_dir))
            ee_choice = load_choice_sets(ee_path)
            log("EE: loaded %d EE OD pair(s) from %s"
                % (len(ee_choice), ee_path))
            widened = (n_warmup > 0) if ee_window_widened is None \
                else bool(ee_window_widened)
            ee_window = EE_WINDOW_WIDENED if widened else EE_WINDOW
            dist = read_ee_distribution(
                os.path.join(dist_dir, "ee_od_distribution.csv"))
            dist, dropped, dropped_share = _filter_to_choice_set(
                dist, ee_choice, "EE")
            units = [(o, d, fn, tn) for o, d, fn, tn, _ in dist]
            shares = [s for *_, s in dist]
            rows, prefs = _generate_group(
                rng, units, shares, n_ee, ee_choice, None, None,
                id_base=EE_ID_BASE, use_unit_nodes=False, window=ee_window)
            total += _write_group(rows, prefs)
            stats["ee"] = {"n": n_ee, "ods_kept": len(dist),
                           "ods_dropped": dropped,
                           "dropped_share": dropped_share,
                           "window": ee_window,
                           "choice_sets_path": ee_path}
            log("EE: %d agents, %d directed OD pairs (%d dropped, "
                "no choice set), departures uniform %.0f-%.0f"
                % (n_ee, len(dist), dropped, ee_window[0], ee_window[1]))
        else:
            stats["ee"] = {"n": 0, "ods_kept": 0, "ods_dropped": 0,
                           "dropped_share": 0.0}

        # --- warmup (960-1019, empirical profile) ---
        if n_warmup > 0:
            dist = read_od_distribution(
                os.path.join(dist_dir, "warmup_od_distribution.csv"))
            prof = read_departure_profile(
                os.path.join(dist_dir, "warmup_departure_profile.csv"),
                expected_range=(960, 1019))
            dist, dropped, dropped_share = _filter_to_choice_set(
                dist, choice, "warmup")
            units = [(o, d) for o, d, _ in dist]
            shares = [s for _, _, s in dist]
            minutes = [m for m, _ in prof]
            mshares = [s for _, s in prof]
            rows, prefs, paths = _generate_group(
                rng, units, shares, n_warmup, choice, minutes, mshares,
                id_base=WARMUP_ID_BASE, return_paths=True)
            n_unknown = 0
            if warmup_enroute_only:
                link_path = _find_input_link(data_dir, dist_dir,
                                             network_dir)
                if link_path is None:
                    # Only reachable with no explicit network_dir;
                    # _find_input_link raises on a bad explicit one.
                    raise FileNotFoundError(
                        "input_link.csv not found for the warmup "
                        "still-en-route filter: looked in %s, %s, and "
                        "../network relative to each. Pass "
                        "network_dir / --network-dir."
                        % (data_dir, dist_dir))
                freeflow = _load_free_flow_times(link_path)
                rows, prefs, n_unknown = _filter_warmup_enroute(
                    rows, prefs, paths, freeflow, warmup_buffer_min)
                unknown_share = n_unknown / float(n_warmup)
                if unknown_share > WARMUP_UNKNOWN_FAIL_SHARE:
                    raise ValueError(
                        "warmup still-en-route filter: %d of %d "
                        "warmup agents (%.1f%%) have a route "
                        "containing a link missing from %s, above "
                        "the %.0f%% limit. Unknown routes are always "
                        "kept, so at this share the filter would "
                        "mostly keep everyone; the link file almost "
                        "certainly doesn't match the choice sets. "
                        "Check that network_dir and the choice sets "
                        "come from the same network build."
                        % (n_unknown, n_warmup,
                           100.0 * unknown_share, link_path,
                           100.0 * WARMUP_UNKNOWN_FAIL_SHARE))
                if unknown_share > WARMUP_UNKNOWN_WARN_SHARE:
                    log("WARNING: %d of %d warmup agents (%.2f%%) "
                        "have a route containing a link missing "
                        "from %s and were kept unconditionally. "
                        "That should be essentially zero when the "
                        "choice sets and link file come from the "
                        "same build, so check the pairing before "
                        "trusting this level."
                        % (n_unknown, n_warmup,
                           100.0 * unknown_share, link_path))
                log("warmup still-en-route filter: kept %d of %d "
                    "warmup agents (%.1f%%), dropped %d predicted "
                    "finished by 17:00 (departure + free-flow route "
                    "time + %.1f min buffer <= 1020; %d kept with "
                    "unknown route time; link times from %s)"
                    % (len(rows), n_warmup,
                       100.0 * len(rows) / n_warmup,
                       n_warmup - len(rows), warmup_buffer_min,
                       n_unknown, link_path))
            total += _write_group(rows, prefs)
            stats["warmup"] = {"n": len(rows), "ods_kept": len(dist),
                               "ods_dropped": dropped,
                               "dropped_share": dropped_share,
                               "n_generated": n_warmup,
                               "n_dropped_enroute": n_warmup - len(rows),
                               "n_unknown_route_time": n_unknown,
                               "enroute_only": bool(warmup_enroute_only),
                               "buffer_min": warmup_buffer_min}
            log("warmup: %d agents written (%d generated), %d OD "
                "pairs (%d dropped, no choice set)"
                % (len(rows), n_warmup, len(dist), dropped))
        else:
            stats["warmup"] = {"n": 0, "ods_kept": 0, "ods_dropped": 0,
                           "dropped_share": 0.0}

    except BaseException:
        agent_fh.close()
        weights_fh.close()
        for tmp in (tmp_agent, tmp_weights):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    agent_fh.close()
    weights_fh.close()
    os.replace(tmp_agent, out_agent_csv)
    os.replace(tmp_weights, out_weights_csv)
    stats["total"] = total
    log("wrote %s (%d agents) and %s"
        % (out_agent_csv, total, out_weights_csv))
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
                    help="EE agents (departures uniform over the EE "
                         "window; see --ee-window)")
    ap.add_argument("--ee-choice-sets", default=None,
                    help="path to ee_choice_sets.pkl (default: search "
                         "data-dir, dist-dir, and ../choice_sets)")
    ap.add_argument("--ee-window", choices=("auto", "peak", "widened"),
                    default="auto",
                    help="EE departure window: auto = 900-1080 when "
                         "warmup agents were requested else 1020-1080; "
                         "peak = 1020-1080; widened = 900-1080 "
                         "(requires the simulation window widened "
                         "to 900)")
    ap.add_argument("--n-warmup", type=int, default=0,
                    help="warmup agents (departures 960-1019)")
    ap.add_argument("--warmup-enroute-only", action="store_true",
                    help="generate the full warmup group, then keep "
                         "only agents predicted to still be traveling "
                         "at 17:00 (departure + free-flow route time "
                         "+ --warmup-buffer-min > 1020). Kept agents "
                         "are an exact subset of the unfiltered run.")
    # Default None, not the real default, so main() can tell an
    # explicit buffer from no buffer at all and reject one given
    # without the filter flag (it would otherwise do nothing).
    ap.add_argument("--warmup-buffer-min", type=float, default=None,
                    help="congestion buffer in minutes for "
                         "--warmup-enroute-only, which it requires "
                         "(default: %s)" % WARMUP_BUFFER_DEFAULT_MIN)
    ap.add_argument("--network-dir", default=None,
                    help="folder with input_link.csv; when given the "
                         "file must be there, with no fallback search "
                         "(default: search data-dir, dist-dir, and "
                         "../network)")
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
    if args.warmup_buffer_min is not None \
            and not args.warmup_enroute_only:
        print("ERROR: --warmup-buffer-min only means something with "
              "--warmup-enroute-only; without the filter the full "
              "warmup group is written and the buffer would be "
              "silently ignored.", file=sys.stderr)
        return 2
    if args.warmup_buffer_min is None:
        args.warmup_buffer_min = WARMUP_BUFFER_DEFAULT_MIN
    try:
        widened = {"auto": None, "peak": False,
                   "widened": True}[args.ee_window]
        stats = generate_agents(
            args.data_dir, args.dist_dir, args.n_internal, args.n_ee,
            args.n_warmup, args.seed, args.level,
            args.out_agent, args.out_weights,
            ee_choice_sets_path=args.ee_choice_sets,
            ee_window_widened=widened,
            warmup_enroute_only=args.warmup_enroute_only,
            warmup_buffer_min=args.warmup_buffer_min,
            network_dir=args.network_dir)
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

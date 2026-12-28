#!/usr/bin/env python3
"""Test 4: Dynamic User Equilibrium as the information baseline (WINNER).

Merged from two independent implementations (/tmp/build_A and /tmp/build_B),
both targeting the MSA procedure for Dynamic User Equilibrium from Bingrong
Sun's 2018 dissertation (Chapter 4, Test 4; after Sheffi 1985):

  Step 0: keep every agent's generated template path, matched to its
          choice-set slot (distributed endpoints and slot multiplicity
          are preserved; free-flow-shortest is only a fallback for a
          template path that matches no slot), set n = 1, simulate.
  Step 1: read link travel times from the current simulated pattern.
  Step 2: direction finding - all-or-nothing auxiliary assignment: every
          agent's shortest-travel-time route under the current link times.
  Step 3: move - each agent switches to its auxiliary route with probability
          alpha = 1/(n+1), otherwise keeps its current route (agent-level
          MSA, Halbert's 1/(itr+1)). The first move uses alpha = 0.5, never
          the all-or-nothing alpha = 1.0.
  Step 4: re-simulate, recompute the relative gap
          (current_TT - shortest_TT) / shortest_TT, repeat until the gap
          falls below 0.1% or the iteration cap is hit. The gap always
          uses FRESH link times from the just-finished DTALite run.

Key assumption (dissertation, Chapter 4): the operator assumes ALL drivers
minimize travel time only. The converged UE routes are written out; they are
the routes the operator would broadcast as guidance in Test 4. How users with
true preferences react to that guidance is a separate step (deferred here).

Merge notes (validator's verdict):
  Base is build A: ragged-CSV reader for DTALite's link outputs (handles the
  trailing-comma quirk; build B's plain pd.read_csv would silently fall back
  to free-flow), cross-platform DTALite launch (native ./DTALite, DTALite.exe
  on Windows, wine fallback on Linux; build B's bare exe path fails on
  Linux), tolerant demand parsing (NaN-safe numerics; departure column
  optional), OD mapping derived from choice-set route endpoints (robust to
  row ordering; build B assumes row-major (origin-1)*24+(dest-1)), trailing
  ";" path normalization, vehicle-hours reporting.
  Taken from build B: run.log file logging, delete-stale-outputs freshness
  discipline, CRLF line endings on input_agent.csv (Windows/DTALite
  convention), the spec-faithful loop guard (skip the MSA loop entirely when
  the Step-0 gap is already below tolerance), and CLI overrides for the
  choice-set / demand / network / exe paths plus the DTALite timeout.
  Fixed in the merge: network rows with no usable time now warn instead of
  being skipped silently; link-time aggregation is always mean-over-timestamp
  when a timestamp column exists.

  Final review (2026-10-11): fixed relative_gap never accumulating sp_sum
  (the gap was always inf, so the MSA could never report convergence);
  fixed the _run summary block referencing t_start from main's scope
  (NameError at the end of the run); added a warning when the choice set
  does not hold the expected 576 OD rows.
  Fix pass (2026-10-13): load_network is bounded to the first link table
  (the sheet's second sub-table shares (u,v) keys with empty free-flow
  cells and used to overwrite all good times with NaN); route_time scores
  pairs missing from both tables as inf instead of 0.0; missing DTALite
  link outputs now raise UEError instead of a free-flow fallback that
  could report false convergence; all-NaN vehicle-hours reported as n/a;
  write_input drops Unnamed:/helper columns; NaN template paths written
  as empty strings; outputs backed up before overwrite on re-run.

Usage:
  python scenarios_ue.py --data-dir <sandbox> [--result-dir results/ue_baseline]
                     [--seed 42] [--max-iters 20] [--gap-threshold 0.001]
                     [--choice-mat ...] [--demand-csv ...] [--network-xlsx ...]
                     [--exe ...] [--timeout 3600]
"""

import argparse
import gc
import csv
import io
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import netconfig

import engine as _engine_mod
import resource_profiler
import numpy as np
import pandas as pd
import scipy.io as sio


def _call_timeout_default(baltimore, siouxfalls_s):
    """Per-call DTALite budget when --timeout wasn't given.

    Baltimore matches progress.dtalite_timeout at 2 h -- the same call
    shouldn't get a different budget depending on which script makes it
    -- and DTALITE_CALL_TIMEOUT_S overrides both. Sioux Falls keeps
    this script's own long-standing default.
    """
    raw = os.environ.get("DTALITE_CALL_TIMEOUT_S")
    if raw:
        try:
            override = float(raw)
        except ValueError:
            override = 0.0
        if override > 0:
            return override
    return 7200 if baltimore else siouxfalls_s


class UEError(Exception):
    """Clean, user-facing failure (bad inputs, DTALite failure, ...)."""


# Frozen background traffic (v1.2). Halbert's MATLAB convention
# (msa_baseline_v3_noKB.m): agent-ID bands classify background traffic.
# Internal agents have ID < 60,000,000; EE (external/external
# through-trip) agents are 60,000,000-69,999,999; warmup agents are
# >= 70,000,000. Background agents stay on their given paths (frozen),
# are never re-routed or tournamented, and are excluded from internal
# stats (satisfaction, vehicle-hours) while still contributing to link
# volumes/congestion via DTALite. Sioux Falls agent IDs are all
# < 60,000,000, so these guards are no-ops there.
BACKGROUND_ID_MIN = 60000000
WARMUP_ID_MIN = 70000000


def is_background_agent(agent_id):
    """True for EE and warmup (background) agents, by ID band."""
    try:
        return int(float(agent_id)) >= BACKGROUND_ID_MIN
    except (TypeError, ValueError):
        return False


def agent_band(agent_id):
    """'internal', 'ee', or 'warmup', by Halbert's ID bands."""
    try:
        aid = int(float(agent_id))
    except (TypeError, ValueError):
        return "internal"
    if aid >= WARMUP_ID_MIN:
        return "warmup"
    if aid >= BACKGROUND_ID_MIN:
        return "ee"
    return "internal"


def count_agent_bands(agent_ids):
    """(n_int, n_ee, n_wu) counts by ID band (Halbert: n_int_c / n_ee_c / n_wu_c)."""
    n_int = n_ee = n_wu = 0
    for aid in agent_ids:
        band = agent_band(aid)
        if band == "warmup":
            n_wu += 1
        elif band == "ee":
            n_ee += 1
        else:
            n_int += 1
    return n_int, n_ee, n_wu


def backup_existing(path):
    """Rename an existing output to a timestamped backup; return its new path."""
    p = Path(path)
    if not p.exists():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    target = p.with_name(p.name + ".bak_" + stamp)
    n = 1
    while target.exists():
        n += 1
        target = p.with_name(p.name + ".bak_%s_%d" % (stamp, n))
    p.rename(target)
    return target


class Logger(object):
    """Console + run.log logger (from build B)."""

    def __init__(self, log_path=None):
        self.lines = []
        self._fh = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            backup_existing(log_path)
            self._fh = open(log_path, "w")

    def __call__(self, msg):
        line = str(msg)
        print(line, flush=True)
        self.lines.append(line)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None


def find_header_row(raw, required=("init", "term"), scan=15):
    for i in range(min(scan, len(raw))):
        cells = [str(c).lower() for c in raw.iloc[i].tolist()]
        joined = " ".join(cells)
        if all(r in joined for r in required):
            return i
    return None


# (from, to) pairs that appear more than once in input_link.csv (5,141
# in the Baltimore file). load_network_baltimore keeps the first row's
# free-flow time for each pair; the link-time readers below average all
# rows for the pair, so the two tables disagree on those links. Whether
# the duplicates are exact duplicate rows or genuine parallel links is
# still an open data question; until it is resolved the link-time
# readers warn when they average a duplicated pair (see
# _try_stream_link_time_means and load_link_times).
_DUPLICATE_LINK_PAIRS = set()


def load_network_baltimore(path, log):
    """Baltimore: input_link.csv -> {(u, v): free-flow minutes}."""
    freeflow = {}
    n_skipped = 0
    n_unparsable = 0
    n_nonpositive = 0
    n_duplicate = 0
    _DUPLICATE_LINK_PAIRS.clear()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                u = int(float(row["from_node_id"]))
                v = int(float(row["to_node_id"]))
                fft_raw = row.get("free_flow_time")
                if fft_raw:
                    fft = float(fft_raw)
                else:
                    # free_speed = 0 raises ZeroDivisionError; it is
                    # caught below and the row is skipped like any
                    # other unparsable row (an explicit 0 must not
                    # crash the run with an unhandled traceback).
                    fft = float(row["length"]) / float(row["free_speed"]) * 60.0
            except (ValueError, TypeError, KeyError, ZeroDivisionError):
                n_skipped += 1
                n_unparsable += 1
                continue
            if fft <= 0:
                n_skipped += 1
                n_nonpositive += 1
                continue
            if (u, v) in freeflow:
                n_skipped += 1
                n_duplicate += 1
                _DUPLICATE_LINK_PAIRS.add((u, v))
                continue
            freeflow[(u, v)] = fft
    if n_skipped:
        log("warning: %d link rows skipped "
            "(unparsable: %d, free-flow time <= 0: %d, duplicate link: %d)"
            % (n_skipped, n_unparsable, n_nonpositive, n_duplicate))
    log("network: %d links" % len(freeflow))
    return freeflow


def load_network(path, log):
    raw = pd.read_excel(path, header=None)
    hrow = find_header_row(raw)
    if hrow is None:
        raise UEError("could not find link-table header row in %s" % path)
    header = [str(c).strip().lower() for c in raw.iloc[hrow].tolist()]
    data = raw.iloc[hrow + 1:].reset_index(drop=True)

    def colkey(*needles):
        for i, name in enumerate(header):
            if all(nd in name for nd in needles):
                return i
        return None

    c_from = colkey("init")
    c_to = colkey("term")
    c_len = colkey("length")
    c_fft = colkey("free", "time")
    c_spd = colkey("speed")
    if c_from is None or c_to is None:
        raise UEError("link table in %s lacks init/term node columns" % path)

    freeflow = {}
    n_skipped = 0       # rows parsed but with no usable free-flow time
    n_unparseable = 0   # rows whose init/term node ids would not parse
    for _, row in data.iterrows():
        try:
            u = int(row[c_from])
            v = int(row[c_to])
        except (ValueError, TypeError):
            n_unparseable += 1
            if freeflow:
                # End of the first link table: the standard SiouxFalls sheet
                # carries a second sub-table further down whose rows share
                # the same (u, v) keys but have empty free-flow cells. Reading
                # to the bottom of the sheet would let those rows overwrite
                # the good times (silently: float(nan) raises nothing and
                # nan <= 0 is False).
                break
            continue
        fft = None
        if c_fft is not None:
            try:
                fft = float(row[c_fft])
            except (ValueError, TypeError):
                fft = None
        if ((fft is None or pd.isna(fft) or fft <= 0)
                and c_len is not None and c_spd is not None):
            try:
                length = float(row[c_len])
                speed = float(row[c_spd])
                if length > 0 and speed > 0:
                    fft = length / speed * 60.0
            except (ValueError, TypeError):
                pass
        if fft is None or pd.isna(fft) or fft <= 0:
            # Merge fix: warn instead of silently dropping the link.
            n_skipped += 1
            continue
        if (u, v) in freeflow:
            log("warning: duplicate link row for (%d, %d); keeping the first "
                "free-flow time %.2f" % (u, v, freeflow[(u, v)]))
            continue
        freeflow[(u, v)] = fft
    if n_unparseable:
        log("warning: %d rows had unparseable init/term node ids and were skipped"
            % n_unparseable)
    if n_skipped:
        log("warning: %d link rows had no usable free-flow time and were skipped"
            % n_skipped)
    if not freeflow:
        raise UEError("no usable free-flow link times in %s" % path)
    log("network: %d directed links with free-flow times" % len(freeflow))
    return freeflow


def unwrap_cell(value):
    if isinstance(value, np.ndarray) and value.size > 0:
        text = str(value.flat[0]).strip()
        if text:
            return text
    elif isinstance(value, str) and value.strip():
        return value.strip()
    return None


def load_choiceset_baltimore(path, log):
    """Baltimore: choice_sets.pkl -> (od_lookup, od_routes).

    Same contract as load_choiceset, but ODs are zones (mirrors the
    MATLAB od_path_map keyed by (origin_zone, dest_zone)).
    """
    import pickle as _pickle
    with open(path, "rb") as fh:
        choice_dict = _pickle.load(fh)
    od_lookup = {}
    od_routes = []
    for oz, dz in sorted(choice_dict.keys()):
        routes = []
        for nodes in choice_dict[(oz, dz)]:
            nodes = [int(x) for x in nodes]
            if len(nodes) >= 2:
                routes.append(nodes)
        if routes:
            od_lookup[(oz, dz)] = len(od_routes)
            od_routes.append(routes)
    if not od_routes:
        raise UEError("no valid routes found in %s" % path)
    log("choiceset: %d OD pairs, %d total routes"
        % (len(od_routes), sum(len(r) for r in od_routes)))
    return od_lookup, od_routes


def load_choiceset(path, log):
    mat = sio.loadmat(path)
    if "finallist" not in mat:
        raise UEError("%s has no 'finallist' variable" % path)
    table = mat["finallist"].T  # [od_idx, route_idx]; (576, 10) for Sioux Falls
    od_lookup = {}
    od_routes = []
    for i in range(table.shape[0]):
        routes = []
        for j in range(table.shape[1]):
            text = unwrap_cell(table[i, j])
            if text is None:
                continue
            try:
                nodes = [int(x) for x in text.split(";") if x.strip()]
            except ValueError:
                continue
            if len(nodes) >= 2:
                routes.append(nodes)
        if routes:
            # OD identity from the route endpoints themselves: robust to any
            # row ordering of the choice-set matrix.
            od = (routes[0][0], routes[0][-1])
            od_lookup[od] = len(od_routes)
            od_routes.append(routes)
    if not od_routes:
        raise UEError("no valid routes found in %s" % path)
    if len(od_routes) != 576:
        # The Sioux Falls choice set is 576 OD rows; anything else usually
        # means the .mat orientation assumption above is wrong.
        log("warning: expected 576 OD rows, found %d" % len(od_routes))
    log("choiceset: %d OD pairs, %d total routes (matrix %s)"
        % (len(od_routes), sum(len(r) for r in od_routes), table.shape))
    return od_lookup, od_routes


def detect_columns(df, log):
    cols = list(df.columns)
    lowered = {c: str(c).strip().lower() for c in cols}

    def find(*needles, exclude=()):
        for c in cols:
            name = lowered[c]
            if all(n in name for n in needles) and not any(e in name for e in exclude):
                return c
        return None

    agent_col = find("agent_id")
    # Prefer node IDs over zone IDs: the choice set is node-based.
    if netconfig.is_baltimore():
        origin_col = find("from_zone_id") or find("origin")
        dest_col = (find("to_zone_id")
                    or find("destination"))
    else:
        origin_col = find("from_origin_node_id") or find("from_zone_id") or find("origin")
        dest_col = (find("to_destination_node_id") or find("to_zone_id")
                or find("destination", exclude=("origin",)))
    path_col = find("path_node_sequence")
    dep_col = find("departure")  # optional; detected but not required
    missing = [n for n, c in (("agent_id", agent_col), ("origin", origin_col),
                              ("destination", dest_col), ("path", path_col)) if c is None]
    if missing:
        raise UEError("demand file lacks columns: %s" % ", ".join(missing))
    return agent_col, origin_col, dest_col, path_col, dep_col


_missing_link_pairs = set()


def route_time(link_pairs, link_time, freeflow, log=None):
    """Sum travel time over link pairs.

    Pairs missing from both link-time tables used to score 0.0, biasing
    shortest-path choice *toward* routes over missing links. They now score
    infinite time instead, and the first miss logs a warning.
    """
    total = 0.0
    for pair in link_pairs:
        if pair in link_time:
            total += link_time[pair]
        elif pair in freeflow:
            total += freeflow[pair]
        else:
            total += float("inf")
            if pair not in _missing_link_pairs:
                _missing_link_pairs.add(pair)
                msg = ("warning: link %s missing from both link-time tables; "
                       "scoring it as infinite time" % (pair,))
                if log is None:
                    print(msg, flush=True)
                else:
                    log(msg)
    return total


def _route_time_flat(nodes, link_time, freeflow, log=None):
    """route_time over a flat node array slice.

    Links are summed in path order with plain Python float addition,
    exactly as route_time does over link-pair tuples, so the result is
    bit-identical. (No numpy summation: pairwise summation would
    reorder additions and could flip near-tie route choices.)
    """
    total = 0.0
    for k in range(len(nodes) - 1):
        pair = (int(nodes[k]), int(nodes[k + 1]))
        if pair in link_time:
            total += link_time[pair]
        elif pair in freeflow:
            total += freeflow[pair]
        else:
            total += float("inf")
            if pair not in _missing_link_pairs:
                _missing_link_pairs.add(pair)
                msg = ("warning: link %s missing from both link-time tables; "
                       "scoring it as infinite time" % (pair,))
                if log is None:
                    print(msg, flush=True)
                else:
                    log(msg)
    return total


class _FlatRoutes:
    """Choice-set routes as flat int32 node arrays (evaluation only).

    Duplicate slots (multiplicity-as-frequency) are deduplicated here:
    slot_to_distinct maps each slot to its distinct route, and
    slot_tts() expands distinct-route times back to the full slot
    list, so best-slot selection and tie-breaking are identical to
    evaluating every slot. Generation/initial assignment never use
    this; they keep the full slot list.
    """

    __slots__ = ("nodes", "offsets", "slot_to_distinct", "n_slots")

    def __init__(self, routes):
        distinct = []
        index = {}
        self.slot_to_distinct = []
        for r in routes:
            key = tuple(r)
            j = index.get(key)
            if j is None:
                j = len(distinct)
                index[key] = j
                distinct.append(key)
            self.slot_to_distinct.append(j)
        self.n_slots = len(routes)
        flat = [node for key in distinct for node in key]
        dtype = (np.int32 if not flat or
                 max(abs(int(x)) for x in flat) < 2 ** 31 else np.int64)
        self.nodes = np.array(flat, dtype=dtype)
        offsets = [0]
        for key in distinct:
            offsets.append(offsets[-1] + len(key))
        self.offsets = np.array(offsets, dtype=np.int64)

    def slot_nodes(self, slot):
        """The node array for one slot, duplicates included."""
        j = self.slot_to_distinct[slot]
        return self.nodes[self.offsets[j]:self.offsets[j + 1]]

    def slot_string(self, slot):
        return ";".join(str(int(x)) for x in self.slot_nodes(slot)) + ";"

    def first_slot_by_nodes(self):
        """{node tuple: first slot holding it}, Step 0's lookup.

        Built from the distinct routes, so a route repeated for
        multiplicity is hashed once and still maps to the first slot
        that holds it, which is what setdefault over the full slot
        list gave.
        """
        first = {}
        for slot, j in enumerate(self.slot_to_distinct):
            first.setdefault(j, slot)
        return {tuple(int(x) for x in
                      self.nodes[self.offsets[j]:self.offsets[j + 1]]): slot
                for j, slot in first.items()}

    def slot_tts(self, link_time, freeflow, log=None):
        distinct_tts = [
            _route_time_flat(
                self.nodes[self.offsets[j]:self.offsets[j + 1]],
                link_time, freeflow, log)
            for j in range(len(self.offsets) - 1)]
        return [distinct_tts[j] for j in self.slot_to_distinct]


def read_dtalite_csv(path, log):
    # DTALite's link-MOE files are ragged: data rows can carry more fields
    # (trailing comma) or fewer fields than the header row, which silently
    # misaligns a plain pd.read_csv. Align every row to the header width.
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = [ln for ln in text.splitlines() if ln.strip()]
    if not rows:
        raise ValueError("empty file")
    header = [c.strip() for c in rows[0].split(",")]
    n = len(header)
    data = []
    for ln in rows[1:]:
        fields = [f.strip() for f in ln.split(",")]
        while len(fields) > n and fields[-1] == "":
            fields.pop()
        if len(fields) > n:
            fields = fields[:n]
        while len(fields) < n:
            fields.append("")
        data.append(fields)
    return pd.DataFrame(data, columns=header)


# output_LinkMOE.csv and output_link.csv are deleted here too: the
# post-MSA copy loop saves one of them as predicted_LinkMOE.csv, so a
# stale copy from a previous run must never survive into this run.
# (DTALite does not always write output_link.csv -- deleting a file
# that does not exist is a no-op -- but when it does exist it must be
# fresh.)
STALE_OUTPUTS = ("output_agent.csv",
                 "output_LinkTDMOE.csv", "Each iteration.csv",
                 "output_LinkMOE.csv", "output_link.csv")


def dtalite_command(data_dir, exe_override, log):
    if exe_override:
        exe = Path(exe_override)
        if not exe.exists():
            raise UEError("DTALite executable not found: %s" % exe_override)
        return [str(exe)]
    if sys.platform.startswith("win"):
        exe = data_dir / "DTALite.exe"
        if not exe.exists():
            raise UEError("DTALite.exe not found in %s" % data_dir)
        return [str(exe)]
    native = data_dir / "DTALite"
    if native.exists() and os.access(str(native), os.X_OK):
        return [str(native)]
    exe = data_dir / "DTALite.exe"
    if exe.exists() and shutil.which("wine"):
        return ["wine", str(exe)]
    raise UEError("no runnable DTALite found in %s "
                  "(need ./DTALite, or DTALite.exe plus wine)" % data_dir)


def _csv_has_data_row(path):
    """True when a CSV holds a non-blank line after its header."""
    try:
        with open(path, "rb") as f:
            if not f.readline().strip():
                return False
            for line in f:
                if line.strip().strip(b","):
                    return True
    except OSError:
        return False
    return False


def _verify_outputs(data_dir, since, engine_label):
    """Fail unless output_agent.csv and output_LinkTDMOE.csv hold
    data rows from this call. DTALite exits 0 on input rejection /
    mid-assignment stops, leaving header-only files that existence
    checks (the old `refreshed` test) counted as success; a
    header-only output must fail the job here, not flow into the MSA
    as zero link times / zero vehicle-hours. Returns the refreshed
    list (watched outputs holding data rows)."""
    for name in ("output_agent.csv", "output_LinkTDMOE.csv"):
        p = data_dir / name
        if not _csv_has_data_row(str(p)):
            raise UEError(
                "%s exited 0 but %s is missing/header-only; the agent "
                "file was likely rejected at load or the run stopped "
                "early" % (engine_label, p))
        if since is not None and p.stat().st_mtime < since - 2:
            raise UEError(
                "%s exited 0 but %s is stale (predates the call); it "
                "did not refresh its outputs" % (engine_label, p))
    return [name for name in STALE_OUTPUTS
            if _csv_has_data_row(str(data_dir / name))]


def run_dtalite(data_dir, exe_override, timeout_s, log, engine=None,
                iteration=None):
    _engine = _engine_mod.resolve(engine)
    cmd = None
    if _engine == "pysim":
        try:
            _engine_mod.pysim_command(data_dir)
        except RuntimeError as exc:
            raise UEError(str(exc))
        if exe_override:
            raise UEError(
                "--exe is a DTALite executable override and cannot be "
                "combined with --engine pysim")
    else:
        # Resolve the executable BEFORE deleting stale outputs, so a
        # missing-exe run cannot destroy prior outputs and then raise.
        cmd = dtalite_command(data_dir, exe_override, log)
    # Freshness discipline (from build B): delete stale outputs before each
    # run so nothing below can mistake a previous iteration's files for new.
    # A file that cannot be deleted is fatal for the same reason.
    for name in STALE_OUTPUTS:
        p = data_dir / name
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise UEError(
                "could not delete stale output %s: %s; refusing to run"
                % (p, exc))
    if _engine == "pysim":
        log("running PySim (%s) ..." % " ".join(
            _engine_mod.pysim_command(data_dir)))
        t0 = time.time()
        try:
            _engine_mod.run_pysim(data_dir, timeout_s, "scenarios_ue",
                                  iteration=iteration)
        except RuntimeError as exc:
            raise UEError(str(exc))
        log("PySim finished in %.0f s" % (time.time() - t0))
        return _verify_outputs(data_dir, t0, "PySim")
    log("running DTALite (%s) ..." % " ".join(cmd))
    t0 = time.time()
    try:
        proc = resource_profiler.run_subprocess(
            cmd, phase="dtalite_ue", iteration=iteration,
            cwd=str(data_dir), stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise UEError("DTALite timed out after %d seconds" % timeout_s)
    except OSError as exc:
        raise UEError("could not launch DTALite (%s)" % exc)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = tail[-1] if tail else "no output captured"
        raise UEError("DTALite exited with code %d: %s" % (proc.returncode, detail))
    log("DTALite finished in %.0f s" % (time.time() - t0))
    return _verify_outputs(data_dir, t0, "DTALite")


# Reaction window (minutes after midnight): link times for the UE
# auxiliary pattern and gap must come from the 17:00-18:00 peak hour,
# not averaged over the warmup hour and post-peak tail.
LINK_TIME_WINDOW_MIN = (1020.0, 1080.0)


def _timestamp_minutes(raw):
    """Parse a TDMOE timestamp to minutes after midnight, or None.

    Accepts plain minutes (1020, 1020.5), hours (17, 17.5 -- values
    <= 24), and HH:MM[:SS] strings.
    """
    text = str(raw).strip()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        try:
            return int(parts[0]) * 60.0 + float(parts[1])
        except (ValueError, IndexError):
            return None
    try:
        val = float(text)
    except ValueError:
        return None
    if val != val:
        return None
    return val * 60.0 if val <= 24.0 else val


def _try_stream_link_time_means(path, log):
    """Streaming per-link mean travel times for load_link_times().

    Returns {(int(u), int(v)): float(mean_tt)} when the file has a
    timestamp column (the only case where load_link_times consumes
    means), else None -- meaning "fall back to read_dtalite_csv", which
    preserves the no-timestamp last-wins branch and all warnings exactly.

    Reads line by line (never the whole file) and replicates
    read_dtalite_csv's ragged-row handling: strip fields, align to the
    header width (pop trailing empties, truncate, pad), skip blank lines,
    errors="replace" decoding. u/v/tt coerce via float() (NaN drops, inf
    survives, as with to_numeric errors="coerce"). Grouping is by the
    parsed float (u, v) pair with int() truncation only at the end, and
    each mean divides by its own key's row count. On any read problem
    the caller falls back to the full read (with a warning), so a
    streaming failure costs speed, never correctness.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            header = None
            header_idx = None
            sums = {}
            counts = {}
            seen_pair_ts = set()   # duplicate (u, v, ts): first row wins
            n_window = 0
            n_outside = 0
            for raw in f:
                if not raw.strip():
                    continue
                fields = [fld.strip() for fld in raw.split(",")]
                if header is None:
                    header = fields
                    lowered = [c.strip().lower() for c in header]

                    def find_exact(want):
                        for i, nm in enumerate(lowered):
                            if nm == want:
                                return i
                        return None

                    def find(*needles, exclude=()):
                        for i, nm in enumerate(lowered):
                            if (all(n in nm for n in needles)
                                    and not any(e in nm for e in exclude)):
                                return i
                        return None

                    i_from = find_exact("from_node_id") or find("from", exclude=("transform",))
                    i_to = find_exact("to_node_id") or find("to", exclude=("from",))
                    i_tt = find("travel", "time")
                    i_ts = find("timestamp")
                    if i_from is None or i_to is None or i_tt is None or i_ts is None:
                        return None
                    header_idx = (i_from, i_to, i_tt, i_ts)
                    n = len(header)
                    continue
                while len(fields) > n and fields[-1] == "":
                    fields.pop()
                if len(fields) > n:
                    fields = fields[:n]
                while len(fields) < n:
                    fields.append("")
                i_from, i_to, i_tt, i_ts = header_idx
                try:
                    u = float(fields[i_from])
                    v = float(fields[i_to])
                    tt = float(fields[i_tt])
                except (ValueError, TypeError):
                    continue
                if u != u or v != v or tt != tt:
                    continue
                ts_min = _timestamp_minutes(fields[i_ts])
                if ts_min is not None and not (
                        LINK_TIME_WINDOW_MIN[0] <= ts_min
                        < LINK_TIME_WINDOW_MIN[1]):
                    n_outside += 1
                    continue
                n_window += 1
                dup_key = (u, v, fields[i_ts])
                if dup_key in seen_pair_ts:
                    continue
                seen_pair_ts.add(dup_key)
                key = (u, v)
                sums[key] = sums.get(key, 0.0) + tt
                counts[key] = counts.get(key, 0) + 1
        if header is None or not sums:
            if n_outside and not n_window:
                log("warning: no link-time rows inside the %d-%d min "
                    "window in %s; falling back to unfiltered read"
                    % (LINK_TIME_WINDOW_MIN[0], LINK_TIME_WINDOW_MIN[1],
                       path))
            return None
        if n_outside:
            log("link times: %d rows outside the %d-%d min window "
                "excluded" % (n_outside, LINK_TIME_WINDOW_MIN[0],
                              LINK_TIME_WINDOW_MIN[1]))
        result = {(int(u), int(v)): sums[(u, v)] / counts[(u, v)]
                  for (u, v) in sums}
        # Duplicated (from, to) pairs: the free-flow table keeps the
        # first row, but this mean averages every row for the pair, so
        # the two tables disagree on those links. Warn once per run.
        dup = [k for k in result if k in _DUPLICATE_LINK_PAIRS]
        if dup:
            log("note: %d duplicated (from, to) pair(s) in link times "
                "(e.g. %s); first row per timestamp kept, consistent "
                "with the free-flow table" % (len(dup), dup[:3]))
        return result
    except Exception as exc:
        log("warning: streaming read failed for %s (%s), falling back to full read"
            % (path, exc))
        return None


def load_link_times(data_dir, refreshed, freeflow, log):
    # "output_link.csv" was in this list but DTALite never writes it
    # (and it is never in `refreshed`), so it was dead code.
    for name in ("output_LinkTDMOE.csv", "Each iteration.csv"):
        if name not in refreshed:
            continue
        try:
            # Streaming fast path: with a timestamp column only per-link
            # means are ever consumed, so accumulate sum+count line by
            # line instead of materializing the whole file. None means
            # fall back to the full read below (no timestamp column,
            # unusable file, or streaming failure) -- behavior unchanged.
            _streamed = _try_stream_link_time_means(data_dir / name, log)
            if _streamed is not None:
                log("link times: %d links from %s" % (len(_streamed), name))
                return _streamed
            df = read_dtalite_csv(data_dir / name, log)
        except Exception as exc:
            log("warning: could not read %s (%s)" % (name, exc))
            continue
        cols = list(df.columns)
        lowered = {c: str(c).strip().lower() for c in cols}

        def find_exact(want):
            for c in cols:
                if lowered[c] == want:
                    return c
            return None

        def find(*needles, exclude=()):
            for c in cols:
                nm = lowered[c]
                if all(n in nm for n in needles) and not any(e in nm for e in exclude):
                    return c
            return None

        # Prefer the exact node-id headers: the old substring matcher took
        # the first column containing "to" but not "from", which could misfire
        # on a column like total_volume.
        c_from = find_exact("from_node_id") or find("from", exclude=("transform",))
        c_to = find_exact("to_node_id") or find("to", exclude=("from",))
        c_tt = find("travel", "time")
        if c_from is None or c_to is None or c_tt is None:
            log("warning: %s lacks link travel-time columns, skipped" % name)
            continue
        c_ts = find("timestamp")
        use = df[[c_from, c_to, c_tt]].copy()
        use.columns = ["u", "v", "tt"]
        if c_ts is not None:
            ts_min = df[c_ts].map(_timestamp_minutes)
            in_window = ts_min.isna() | (
                (ts_min >= LINK_TIME_WINDOW_MIN[0])
                & (ts_min < LINK_TIME_WINDOW_MIN[1]))
            if in_window.any() and not in_window.all():
                log("link times: %d rows outside the %d-%d min window "
                    "excluded" % (int((~in_window).sum()),
                                  LINK_TIME_WINDOW_MIN[0],
                                  LINK_TIME_WINDOW_MIN[1]))
                use = use[in_window]
                df = df[in_window]
        use["u"] = pd.to_numeric(use["u"], errors="coerce")
        use["v"] = pd.to_numeric(use["v"], errors="coerce")
        use["tt"] = pd.to_numeric(use["tt"], errors="coerce")
        use = use.dropna()
        if use.empty:
            log("warning: %s has no usable link travel times, skipped" % name)
            continue
        if c_ts is not None:
            # Time-dependent file: mean over in-window timestamps.
            # Duplicate (u, v, timestamp) rows: first wins, matching
            # the free-flow table's first-keep on duplicate links.
            use = use.assign(_ts=df[c_ts].values).drop_duplicates(
                subset=["u", "v", "_ts"], keep="first")
            link_time = use.groupby(["u", "v"])["tt"].mean().to_dict()
        else:
            use = use.drop_duplicates(subset=["u", "v"], keep="first")
            link_time = dict(zip(zip(use["u"], use["v"]), use["tt"]))
        link_time = {(int(u), int(v)): float(t) for (u, v), t in link_time.items()}
        dup = [k for k in link_time if k in _DUPLICATE_LINK_PAIRS]
        if dup:
            log("note: %d duplicated (from, to) pair(s) in link times "
                "(e.g. %s); first row per timestamp kept, consistent "
                "with the free-flow table" % (len(dup), dup[:3]))
        log("link times: %d links from %s" % (len(link_time), name))
        return link_time
    # No usable link times came out of this DTALite run. Falling back to
    # free-flow here would let Step-0's free-flow assignment show a zero
    # relative gap and report a false "converged" with exit 0, so abort.
    raise UEError("no usable link travel times in this DTALite run "
                  "(none of the watched link outputs was refreshed)")


def vehicle_hours(data_dir, refreshed, log):
    name = "output_agent.csv"
    if name not in refreshed:
        return None, "output_agent.csv not refreshed by DTALite"
    try:
        df = read_dtalite_csv(data_dir / name, log)
    except Exception as exc:
        return None, "could not read output_agent.csv (%s)" % exc
    cols = list(df.columns)
    tt_col = None
    for c in cols:
        nm = str(c).strip().lower()
        if "travel" in nm and "time" in nm:
            tt_col = c
            break
    if tt_col is None:
        return None, "no travel-time column in output_agent.csv"
    aid_col = None
    for c in cols:
        if str(c).strip().lower() == "agent_id":
            aid_col = c
            break
    if aid_col is None:
        return None, "no agent_id column in output_agent.csv"
    # Frozen background (v1.2): vehicle-hours count internal
    # agents only; warmup/EE completions are reported
    # separately (Halbert's n_wu_c / n_ee_c / n_int_c).
    # NaN policy (same as preference_reaction.vehicle_hours):
    # exclude-and-report. Agents with a non-numeric travel time
    # (incomplete trips) are excluded from the sum and counted in
    # the note -- never silently undercounted, and never a run
    # failure on their own.
    aids = pd.to_numeric(df[aid_col], errors="coerce")
    n_int, n_ee, n_wu = count_agent_bands(aids.dropna())
    internal = aids < BACKGROUND_ID_MIN
    tt = pd.to_numeric(df.loc[internal, tt_col], errors="coerce")
    if tt.isna().all():
        # Summing an all-NaN column yields 0.0, which would be reported as
        # "0.00 vehicle-hours"; there is really nothing to report.
        return None, "travel-time column %s is all-NaN in output_agent.csv" % tt_col
    n_bad = int(tt.isna().sum())
    try:
        total_min = float(tt.sum())
    except Exception as exc:
        return None, "could not sum %s (%s)" % (tt_col, exc)
    n_valid = int(tt.notna().sum())
    note = ("summed %s over %d internal agents with a valid travel "
            "time (%d warmup + %d EE frozen, excluded)"
            % (tt_col, n_valid, n_wu, n_ee))
    if n_bad:
        note += ("; %d internal agent(s) excluded: non-numeric travel "
                 "time (incomplete trips)" % n_bad)
    return (total_min / 60.0, note)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Test 4: MSA for Dynamic User Equilibrium")
    script_dir = Path(__file__).resolve().parent
    # DTALite_Files/ is read-only: every run must point --data-dir at a
    # writable sandbox copy. No default on purpose -- see the guard below.
    parser.add_argument("--data-dir", default=None,
                        help="writable sandbox copy of the DTALite inputs; REQUIRED")
    parser.add_argument("--result-dir", default=str(script_dir / "results" / "ue_baseline"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--network", default="siouxfalls",
                        choices=["siouxfalls", "baltimore"],
                        help="network: siouxfalls (default) or baltimore")
    parser.add_argument("--max-iters", type=int, default=20)
    parser.add_argument("--gap-threshold", type=float, default=0.001)
    parser.add_argument("--choice-mat", default=None)
    parser.add_argument("--demand-csv", default=None)
    parser.add_argument("--network-xlsx", default=None)
    parser.add_argument("--exe", default=None, help="DTALite executable override")
    parser.add_argument("--engine", default="pysim",
                        choices=["pysim", "dtalite"],
                        help="simulation engine: pysim (default) or dtalite")
    parser.add_argument("--timeout", type=int, default=None,
                        help="seconds to wait for one DTALite run "
                             "(default: 3600 Sioux Falls, 7200 Baltimore, or "
                             "DTALITE_CALL_TIMEOUT_S -- a 700k-agent "
                             "Baltimore iteration ran ~58 min with emissions "
                             "on, so the old caps had no margin)")
    args = parser.parse_args(argv)
    if not args.data_dir:
        parser.error("--data-dir is required: pass a writable sandbox copy of the DTALite inputs (DTALite_Files/ is read-only)")

    netconfig.configure(args.network)

    if args.timeout is None:
        args.timeout = _call_timeout_default(netconfig.is_baltimore(), 3600)

    data_dir = Path(args.data_dir)
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(result_dir / "run.log")
    t_start = time.time()
    try:
        _run(args, data_dir, result_dir, log, t_start)
    except UEError as exc:
        log("ERROR: %s" % exc)
        log.close()
        return 1
    except Exception:
        import traceback
        log("ERROR: unexpected failure\n%s" % traceback.format_exc())
        log.close()
        return 1
    log("total wall time %.0f s" % (time.time() - t_start))
    log.close()
    return 0


def _run(args, data_dir, result_dir, log, t_start):
    dem_path = args.demand_csv or str(data_dir / "input_agent_initial.csv")
    if netconfig.is_baltimore():
        cs_path = args.choice_mat or str(data_dir / "choice_sets.pkl")
        od_lookup, od_routes = load_choiceset_baltimore(cs_path, log)
        cs_check = ("choice set", cs_path)
    else:
        mat_path = args.choice_mat or str(data_dir / "choice set no overlap try.mat")
        od_lookup, od_routes = load_choiceset(mat_path, log)
        cs_check = ("choice set", mat_path)
    net_path = args.network_xlsx or str(data_dir / "SiouxFalls_net.xlsx")
    _checks = [cs_check, ("demand", dem_path)]
    if not netconfig.is_baltimore():
        _checks.append(("network", net_path))
    for label, path in _checks:
        if not Path(path).is_file():
            raise UEError("%s not found: %s" % (label, path))

    log("Test 4 (UE baseline): MSA for Dynamic User Equilibrium")
    log("data dir: %s" % data_dir)
    log("result dir: %s" % result_dir)
    log("seed=%d, max_iters=%d, gap_threshold=%.6f, timeout=%ds"
        % (args.seed, args.max_iters, args.gap_threshold, args.timeout))

    freeflow = (load_network_baltimore(str(data_dir / "input_link.csv"), log)
                if netconfig.is_baltimore()
                else load_network(net_path, log))
    # Flat int32 route storage for evaluation; replaces the
    # tuple-per-link-per-slot materialization (~100M tuples at
    # Baltimore scale). Slot multiplicity is preserved via
    # slot_to_distinct expansion in slot_tts().
    od_flat = [_FlatRoutes(routes) for routes in od_routes]
    # The flat arrays hold every route now, including the strings and
    # endpoints the input writer needs, so the list-of-lists copy can go
    # before the demand table arrives.  At Baltimore scale that copy is
    # the single biggest thing in the process: a Python int per node of
    # every slot, duplicates and all, against four bytes per node of
    # each distinct route here.
    del od_routes
    gc.collect()
    resource_profiler.snapshot("choice_set_loaded",
                               duration_s=time.time() - t_start)

    template = pd.read_csv(dem_path)
    agent_col, origin_col, dest_col, path_col, dep_col = detect_columns(template, log)
    agent_ids = template[agent_col].to_numpy()
    n_agents = len(template)
    log("demand: %d agents" % n_agents)

    origins = pd.to_numeric(template[origin_col], errors="coerce")
    dests = pd.to_numeric(template[dest_col], errors="coerce")
    # Vectorized OD mapping via unique (origin, dest) pairs: the same
    # int() truncation and od_lookup applied once per unique pair and
    # broadcast back, so agent_od/no_od are identical to the per-agent
    # loop.
    _o = origins.to_numpy(dtype=float)
    _d = dests.to_numpy(dtype=float)
    _valid = ~(np.isnan(_o) | np.isnan(_d))
    agent_od = np.full(n_agents, -1, dtype=int)
    if _valid.any():
        _pairs, _inverse = np.unique(
            np.stack([_o[_valid], _d[_valid]], axis=1),
            axis=0, return_inverse=True)
        _mapped = np.array(
            [od_lookup.get((int(a), int(b)), -1) for a, b in _pairs],
            dtype=int)
        agent_od[_valid] = _mapped[_inverse]
    no_od = int((agent_od < 0).sum())
    _aids = pd.to_numeric(template[agent_col], errors="coerce").to_numpy()
    n_int, n_ee, n_wu = count_agent_bands(
        [a for a in _aids if not pd.isna(a)])
    log("background frozen: %d warmup + %d EE agents keep template paths"
        % (n_wu, n_ee))
    # Frozen background (v1.2): background agents are never
    # switchable, so the MSA loop never re-routes them; they
    # keep template paths.
    switchable = (agent_od >= 0) & (_aids < BACKGROUND_ID_MIN)
    n_switch = int(switchable.sum())
    log("agents with a choiceset OD: %d, without: %d (kept on template path)"
        % (n_switch, no_od))
    # The choice set holds no intrazonal (i, i) routes; flag the agents whose
    # demand is intrazonal so they are not silently excluded from the UE.
    n_intrazonal = int(((agent_od < 0) & _valid
                        & (np.trunc(_o) == np.trunc(_d))).sum())
    if n_intrazonal:
        log("warning: %d agents have intrazonal (i,i) demand, which the choice "
            "set does not cover; they stay on their template path" % n_intrazonal)
    if n_switch == 0:
        raise UEError("no agent maps to a choiceset OD pair")

    # A NaN template path would become the literal string "nan"; write it as
    # an empty path instead.
    template_paths = [("" if pd.isna(p) else str(p))
                      for p in template[path_col].tolist()]
    current_route = np.full(n_agents, -1, dtype=int)
    link_time = dict(freeflow)

    # Step 0: keep each agent's generated template path, matched to its
    # choice-set slot. Assigning every agent the free-flow-shortest slot
    # collapsed distributed endpoints onto one route/endpoint pair per
    # zone pair and discarded slot multiplicity. Only a template path
    # matching no slot falls back to free-flow-shortest (counted loudly).
    # Only the zone pairs switchable agents actually sit on need a
    # lookup, and it comes from the flat distinct routes rather than a
    # tuple per slot of the whole 161,117-key choice set.
    slot_lookup = {int(od): od_flat[int(od)].first_slot_by_nodes()
                   for od in np.unique(agent_od[switchable])}
    _step0_t0 = time.time()
    n_matched = n_fallback = 0
    ff_best_cache = {}
    # Group switchable agents by (OD, template string): parse and
    # slot-match once per unique pair, broadcast the result. Counts
    # are multiplied by group size, so matched/fallback totals and
    # every agent's slot are identical to per-agent parsing.
    _step0_groups = {}
    for i in np.flatnonzero(switchable):
        _step0_groups.setdefault(
            (int(agent_od[i]), template_paths[i]), []).append(i)
    for (od, tmpl_str), members in _step0_groups.items():
        try:
            tmpl = tuple(int(x) for x in
                         tmpl_str.replace(",", ";").split(";")
                         if x.strip())
        except ValueError:
            tmpl = ()
        slot = slot_lookup[od].get(tmpl)
        if slot is not None:
            for i in members:
                current_route[i] = slot
            n_matched += len(members)
        else:
            if od not in ff_best_cache:
                best, best_tt = 0, None
                for r, tt in enumerate(
                        od_flat[od].slot_tts(link_time, freeflow, log)):
                    if best_tt is None or tt < best_tt:
                        best, best_tt = r, tt
                ff_best_cache[od] = best
            for i in members:
                current_route[i] = ff_best_cache[od]
            n_fallback += len(members)
    log("Step 0: %d agents kept generated template path/slot, %d fell "
        "back to free-flow-shortest (template matched no slot)"
        % (n_matched, n_fallback))
    if n_fallback:
        log("warning: %d switchable agents' template paths matched no "
            "choice-set slot; their endpoints were NOT preserved"
            % n_fallback)
    # Step 0 is the only reader of the slot lookup and the grouping, and
    # a switchable agent's template string has done its work once its
    # slot is known.  Non-switchable agents keep theirs, because every
    # input write and the final routes file still need it verbatim.
    del slot_lookup, _step0_groups, ff_best_cache
    for _i in np.flatnonzero(switchable):
        template_paths[_i] = ""
    gc.collect()
    resource_profiler.snapshot("ue_step0", iteration=0,
                               duration_s=time.time() - _step0_t0,
                               matched=n_matched, fallback=n_fallback)

    # Path strings cached per (OD, slot); template strings shared.
    _slot_path_str = {}

    def _slot_string(od, slot):
        key = (od, slot)
        txt = _slot_path_str.get(key)
        if txt is None:
            txt = od_flat[od].slot_string(slot)
            _slot_path_str[key] = txt
        return txt

    def path_strings():
        return [_slot_string(int(agent_od[i]), int(current_route[i]))
                if switchable[i] else template_paths[i]
                for i in range(n_agents)]

    # --- stream-write input_agent.csv, byte-identical to the old
    # template.copy() + df.to_csv(lineterminator="\r\n") ---
    # The demand template can carry helper columns (e.g. pandas
    # "Unnamed:" columns) that must not leak into DTALite's
    # input_agent.csv. Static column segments are rendered ONCE by
    # pandas itself (identical float text/quoting), dynamic fields
    # (path, endpoint nodes) are formatted per (OD, slot) and cached,
    # and rows are stream-joined with CRLF. No per-iteration
    # DataFrame copy or full-frame to_csv.
    _write_cols = [c for c in template.columns
                   if not str(c).startswith("Unnamed:")]
    _lowered = {str(c).strip().lower(): c for c in _write_cols}
    _from_node_col = _lowered.get("from_origin_node_id")
    _to_node_col = _lowered.get("to_destination_node_id")
    _dynamic = {path_col: "path"}
    if _from_node_col is not None:
        _dynamic[_from_node_col] = "from_node"
    if _to_node_col is not None:
        _dynamic[_to_node_col] = "to_node"
    # Segments: list of ("static", [per-row text]) or ("dynamic", kind)
    _segments = []
    _static_run = []
    for _c in _write_cols:
        if _c in _dynamic:
            if _static_run:
                _segments.append(("static", _static_run))
                _static_run = []
            _segments.append(("dynamic", _dynamic[_c]))
        else:
            _static_run.append(_c)
    if _static_run:
        _segments.append(("static", _static_run))
    _header = pd.DataFrame(columns=_write_cols).to_csv(
        index=False, lineterminator="\r\n")
    def _strip_eol(txt):
        # Series/DataFrame.to_csv ignores lineterminator="" and still
        # appends "\n"; remove exactly that one trailing newline.
        return txt[:-1] if txt.endswith("\n") else txt

    _rendered = []
    for _kind, _payload in _segments:
        if _kind == "static":
            _txt = template[_payload].to_csv(
                index=False, header=False, lineterminator="\n")
            _lines = _txt.split("\n")
            # to_csv ends with a trailing lineterminator; a quoted
            # field containing a newline would break line splitting,
            # in which case fall back to per-row rendering below.
            if len(_lines) != n_agents + 1 or _lines[-1] != "":
                _lines = [_strip_eol(template[_payload].iloc[[i]].to_csv(
                    index=False, header=False, lineterminator=""
                )) for i in range(n_agents)] + [""]
            _rendered.append(("static", _lines[:-1]))
        else:
            _rendered.append(("dynamic", _payload))

    # The demand DataFrame has given up everything the writer needs:
    # static segments are rendered text, paths live in template_paths or
    # the flat routes, and all that's left is the endpoint columns, kept
    # here as small numeric frames plus a one-row dtype sample each so
    # the formatting below stays pandas' own.  Dropping the frame frees
    # its copy of every path string before the first DTALite call.
    _endpoint_frames = {}
    _endpoint_samples = {}
    for _col in (_from_node_col, _to_node_col):
        if _col is not None:
            _endpoint_frames[_col] = template[[_col]].copy()
            _endpoint_samples[_col] = template[_col].to_numpy(copy=True)[:1]
    del template, origins, dests, _o, _d, _valid
    gc.collect()

    def _csv_field(txt):
        # pandas to_csv default quoting is csv.QUOTE_MINIMAL.
        if not any(ch in txt for ch in ',\"\n\r'):
            return txt
        buf = io.StringIO()
        csv.writer(buf, lineterminator="").writerow([txt])
        return buf.getvalue()

    _field_cache = {}

    def _dynamic_field(kind, i):
        if not switchable[i]:
            # Non-switchable rows keep template values verbatim; the
            # rendered text is cached per row on first write.
            key = (kind, i)
            txt = _field_cache.get(key)
            if txt is None:
                if kind == "path":
                    txt = _csv_field(template_paths[i])
                else:
                    col = (_from_node_col if kind == "from_node"
                           else _to_node_col)
                    txt = _strip_eol(_endpoint_frames[col].iloc[[i]].to_csv(
                        index=False, header=False, lineterminator=""))
                _field_cache[key] = txt
            return txt
        od, slot = int(agent_od[i]), int(current_route[i])
        key = (kind, od, slot)
        txt = _field_cache.get(key)
        if txt is None:
            if kind == "path":
                txt = _csv_field(_slot_string(od, slot))
            else:
                col = (_from_node_col if kind == "from_node"
                       else _to_node_col)
                _nodes = od_flat[od].slot_nodes(slot)
                node = int(_nodes[0] if kind == "from_node" else _nodes[-1])
                # Replicate the old dtype coercion: the value was
                # assigned into a copy of the template column array,
                # then formatted by to_csv. Format a one-row Series
                # built the same way so float/object text matches.
                vals = _endpoint_samples[col].copy()
                vals[0] = node
                txt = _strip_eol(pd.Series(vals).to_csv(
                    index=False, header=False, lineterminator=""))
            _field_cache[key] = txt
        return txt

    def write_input():
        # Streamed a row at a time.  The list of finished lines this
        # replaces held the whole input file in memory again, on top of
        # the rendered segments it was built from, right before DTALite
        # started allocating its own arrays.
        with open(data_dir / "input_agent.csv", "w",
                  encoding="utf-8", newline="") as fh:
            fh.write(_header)
            for i in range(n_agents):
                parts = []
                for kind, payload in _rendered:
                    if kind == "static":
                        parts.append(payload[i])
                    else:
                        parts.append(_dynamic_field(payload, i))
                fh.write(",".join(parts) + "\r\n")

    _iter_t0 = time.time()
    write_input()
    refreshed = run_dtalite(data_dir, args.exe, args.timeout, log,
                            args.engine, iteration=0)
    link_time = load_link_times(data_dir, refreshed, freeflow, log)
    resource_profiler.snapshot("ue_iteration", iteration=0,
                               duration_s=time.time() - _iter_t0)

    # Route times depend only on (zone pair, slot), not on the agent:
    # compute once per OD present among switchable agents instead of
    # once per agent (834k agents vs ~89k zone pairs). Accuracy-identical.
    _od_cache = {"link_time_id": None, "best": {}, "route_tt": {}}

    def _od_route_times():
        if _od_cache["link_time_id"] != id(link_time):
            best, route_tt = {}, {}
            for od in np.unique(agent_od[switchable]):
                tts = od_flat[int(od)].slot_tts(link_time, freeflow, log)
                route_tt[int(od)] = tts
                b = min(range(len(tts)), key=lambda r: tts[r])
                best[int(od)] = (b, tts[b])
            _od_cache.update(link_time_id=id(link_time), best=best,
                             route_tt=route_tt)
        return _od_cache["best"], _od_cache["route_tt"]

    def shortest_routes():
        best, _ = _od_route_times()
        aux = np.zeros(n_agents, dtype=int)
        aux_tt = np.zeros(n_agents)
        idx = np.flatnonzero(switchable)
        aux[idx] = [best[int(agent_od[i])][0] for i in idx]
        aux_tt[idx] = [best[int(agent_od[i])][1] for i in idx]
        return aux, aux_tt

    def relative_gap():
        best, route_tt = _od_route_times()
        idx = np.flatnonzero(switchable)
        # Aggregate agents by (OD, current slot) before summing.
        keys, counts = np.unique(
            np.stack([agent_od[idx], current_route[idx]], axis=1),
            axis=0, return_counts=True)
        cur_sum = sum(int(c) * route_tt[int(od)][int(r)]
                      for (od, r), c in zip(keys, counts))
        od_keys, od_counts = np.unique(agent_od[idx], return_counts=True)
        sp_sum = sum(int(c) * best[int(od)][1]
                     for od, c in zip(od_keys, od_counts))
        if sp_sum <= 0:
            return float("inf")
        return (cur_sum - sp_sum) / sp_sum

    gap = relative_gap()
    log("initial gap after Step 0: %.6f" % gap)

    rng = np.random.default_rng(args.seed)
    order = np.flatnonzero(switchable)
    # Loop guard: if Step 0 already converged, skip the loop entirely.
    n = 1
    iters_done = 0
    converged = gap < args.gap_threshold
    while n <= args.max_iters and not converged:
        _iter_t0 = time.time()
        aux, _ = shortest_routes()          # Step 2: auxiliary pattern
        alpha = 1.0 / (n + 1)               # Step 3: Halbert 1/(itr+1)
        draw = rng.random(n_switch)
        move = draw < alpha
        idx = order[move]
        current_route[idx] = aux[idx]
        write_input()
        refreshed = run_dtalite(data_dir, args.exe, args.timeout, log,
                                args.engine, iteration=n)
        link_time = load_link_times(data_dir, refreshed, freeflow, log)
        gap = relative_gap()                # Step 4: gap on FRESH link times
        iters_done = n
        resource_profiler.snapshot("ue_iteration", iteration=n,
                                   duration_s=time.time() - _iter_t0,
                                   gap=gap)
        log("iter %2d (n=%d, alpha=%.4f): switched %5d agents, gap=%.6f"
            % (n, n, alpha, int(move.sum()), gap))
        if gap < args.gap_threshold:
            converged = True
            break
        n += 1

    if converged:
        log("converged: relative gap %.6f < %.6f after %d iteration(s)"
            % (gap, args.gap_threshold, iters_done))
    else:
        log("UE_NOT_CONVERGED: gap %.6f still above %.6f after %d "
            "iteration(s) (cap reached); routes below are NOT an "
            "equilibrium and must not be consumed as UE truth"
            % (gap, args.gap_threshold, iters_done))

    # Test 6 (Future Traffic Conditions Estimation): save the final MSA
    # iteration link volumes as the "predicted" UE condition.  The reaction
    # phase (preference_reaction.py) will generate the "actual" volumes.
    # Copy before anything else touches data_dir. Only a LinkMOE-format
    # file (output_LinkMOE.csv or output_link.csv) may be copied as
    # predicted_LinkMOE.csv: output_LinkTDMOE.csv is a time-dependent
    # file with different columns, and copying it under the LinkMOE
    # name made the GEH script read it as all-zero volumes. The copied
    # file must also have been refreshed by THIS run's final DTALite
    # call (it is in `refreshed`); a file that merely exists on disk
    # may be stale from a previous run.
    for _link_file in ("output_LinkMOE.csv", "output_link.csv"):
        _src = data_dir / _link_file
        if _src.is_file() and _link_file in refreshed:
            shutil.copy(str(_src), str(result_dir / "predicted_LinkMOE.csv"))
            log("saved predicted link volumes to %s"
                % (result_dir / "predicted_LinkMOE.csv"))
            break
    else:
        log("warning: no fresh link volume file (output_LinkMOE.csv / "
            "output_link.csv) was written by the final MSA iteration; "
            "predicted volumes not saved for Test 6")

    veh_hours, veh_note = vehicle_hours(data_dir, refreshed, log)
    routes_path = result_dir / "ue_routes.csv"
    backup_existing(routes_path)
    pd.DataFrame({agent_col: agent_ids,
                  path_col: path_strings()}).to_csv(routes_path, index=False)
    log("wrote %s (%d agents)" % (routes_path, n_agents))

    summary_path = result_dir / "ue_summary.txt"
    backup_existing(summary_path)
    with open(summary_path, "w") as fh:
        fh.write("Test 4: UE information baseline (MSA, Sheffi 1985)\n")
        fh.write("seed=%d, max_iters=%d, gap_threshold=%.6f, timeout=%ds\n"
                 % (args.seed, args.max_iters, args.gap_threshold, args.timeout))
        fh.write("agents: %d routed (internal), %d kept on template path\n"
                 % (n_switch, no_od + n_ee + n_wu))
        fh.write("background frozen: %d warmup + %d EE (kept on template path)\n"
                 % (n_wu, n_ee))
        fh.write("iterations: %d\n" % iters_done)
        fh.write("final relative gap: %.6f\n" % gap)
        fh.write("converged: %s\n" % converged)
        fh.write("ue_status: %s\n"
                 % ("CONVERGED" if converged else "UE_NOT_CONVERGED"))
        if veh_hours is None:
            fh.write("vehicle-hours: n/a (%s)\n" % veh_note)
        else:
            fh.write("vehicle-hours: %.2f (%.4f per agent; %s)\n"
                     % (veh_hours, veh_hours / n_int, veh_note))
        fh.write("elapsed: %.1f min\n" % ((time.time() - t_start) / 60.0))
        fh.write("---- console log ----\n")
        fh.write("\n".join(log.lines) + "\n")
    resource_profiler.snapshot("ue_end", duration_s=time.time() - t_start,
                               iterations=iters_done)
    log("wrote %s" % summary_path)
    if veh_hours is None:
        log("vehicle-hours: n/a (%s)" % veh_note)
    else:
        log("vehicle-hours: %.2f" % veh_hours)


if __name__ == "__main__":
    sys.exit(main())

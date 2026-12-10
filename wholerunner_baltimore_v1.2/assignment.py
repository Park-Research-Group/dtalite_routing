import numpy as np
import warnings

import netconfig

import engine as _engine_mod
# Suppress the divide-by-zero RuntimeWarning in the member utility tournament
# (assignment.py bscale computation). meanstd2's std row has a zero at index 3;
# MATLAB does the same division silently and gets Inf too -- behavior matches.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                         message="divide by zero*")
try:
    from progress import dtalite_kwargs as _dtalite_kw, kill_dtalite_leftovers, dtalite_timeout as _dtalite_timeout, check_dtalite_outputs
except ImportError:
    def _dtalite_kw():
        return {}
    def _dtalite_timeout():
        return 900
    def check_dtalite_outputs(label, log_path):
            """Fail loud when DTALite exits 0 but leaves empty outputs.
            DTALite's g_ProgramStop() exits 0 mid-assignment, so a zero exit
            code does NOT mean the run completed: the step-0 truncation leaves
            0-byte outputs and only the MOE writers (which never ran) would
            have filled them. Catch that here, at the call site, instead of
            letting a later pandas read die with a context-free EmptyDataError.
            """
            for _name in ("output_agent.csv", "output_LinkTDMOE.csv"):
                _path = os.path.join("DTALite_Files", _name)
                if (not os.path.exists(_path)) or os.path.getsize(_path) == 0:
                    raise RuntimeError(
                        "DTALite wrote an empty %s after %s. The exe exits 0 even "
                        "when it stops mid-assignment, so this means the run stopped "
                        "early -- see %s for the exe's own stop message."
                        % (_name, label, log_path)
                    )

import pandas as pd

from scipy.io import loadmat, savemat

from scipy.sparse import csr_matrix

from pathlib import Path

import subprocess

import pickle

import csv

import os

from traveltimecal import traveltimecal, traveltimecal_fast, traveltimecal_fastv2

from realtimeassignment import comrealtimeassignment, realtimeassignment_fast

import time



def sanitize_dtalite_csv(path):

    """

    DTALite.exe appends a stray trailing comma to the data rows of the CSVs

    it writes, producing ragged files (e.g. a 24-column header with 25-column

    rows) that pandas' strict ``usecols`` parsing rejects with

    ``ValueError: zip() argument 2 is shorter than argument 1``.



    Drop trailing empty fields beyond the header width so the file parses

    cleanly.  Quoting-aware (uses the csv module); only removes *empty*

    trailing fields, so legitimate data is never touched.  No-op when the

    file is already well-formed.

    """

    with open(path, newline="", encoding="utf-8", errors="replace") as f:

        rows = list(csv.reader(f))

    if not rows:

        return

    ncols = len(rows[0])

    changed = False

    fixed = []

    for row in rows:

        while len(row) > ncols and row[-1] == "":

            row = row[:-1]

            changed = True

        fixed.append(row)

    if changed:

        with open(path, "w", newline="", encoding="utf-8") as f:

            csv.writer(f).writerows(fixed)





def sanitize_dtalite_outputs():

    """

    Normalize every ``DTALite_Files/output_*.csv`` after a DTALite.exe run

    (see ``sanitize_dtalite_csv``).  Call this after each

    ``subprocess.run(... DTALite.exe ...)`` so downstream ``pd.read_csv``

    calls see well-formed files -- in serial runs and in parallel sandboxes

    alike (paths are cwd-relative, so they resolve inside ``RunX/`` there).

    """

    d = "DTALite_Files"

    for name in sorted(os.listdir(d)):

        if name.startswith("output_") and name.endswith(".csv"):

            sanitize_dtalite_csv(os.path.join(d, name))





#Need input_agent.csv, output_agent.csv

#Need Each iteration.csv, iteration_LinkTDMOE.csv



# Module-level cache for static route arrays (v27).
# route_length, nc, and link_lookup depend only on the choice set and
# network (not on iteration). Computing them takes ~13 min for Baltimore
# (115k path string parses). Cache across assignment() calls.
_static_route_cache = None
_static_route_cache_key = None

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


def _get_static_route_arrays(choiceset, row_idx, col_idx, link_lengths):
    """Compute (link_lookup, route_length, nc) once, cache by shape."""
    global _static_route_cache, _static_route_cache_key
    key = (choiceset.shape, len(row_idx))
    if _static_route_cache is not None and _static_route_cache_key == key:
        return _static_route_cache
    import numpy as np
    link_lookup = {}
    for _i, (_u, _v) in enumerate(zip(row_idx, col_idx)):
        _key = (int(_u), int(_v))
        if _key not in link_lookup:
            link_lookup[_key] = _i + 1
    nrows, ncols = choiceset.shape
    route_length = np.zeros((nrows, ncols))
    nc = np.zeros((nrows, ncols))
    for col in range(ncols):
        for i in range(nrows):
            path = choiceset[i, col]
            if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":
                continue
            nodes = [int(x) for x in str(path).split(';') if x.strip()]
            if len(nodes) < 2:
                continue
            total = 0.0
            for n1, n2 in zip(nodes[:-1], nodes[1:]):
                idx = link_lookup.get((n1, n2), 0)
                if idx:
                    total += link_lengths[idx - 1, 2]
            route_length[i, col] = total
            nc[i, col] = len(nodes) - 1
    _static_route_cache = (link_lookup, route_length, nc)
    _static_route_cache_key = key
    return _static_route_cache




def _group_agent_paths(agentpath):
    """Group agent row indices by path string: {path: [idx, ...]}.

    Indices per path are in ascending order -- exactly the matches
    the old per-route scan of agentpath returned, built once per
    call instead of once per route.
    """
    grouped = {}
    for idx, p in enumerate(agentpath):
        grouped.setdefault(p, []).append(idx)
    return grouped


def assignment(*args, **kwargs):
    """Timing wrapper around _assignment_impl (v35 instrumentation).

    Prints each call's duration so the DTALite-vs-Python split per
    MSA iteration is visible in the run log. No logic change.
    """
    import time as _time
    _t0 = _time.time()
    _out = _assignment_impl(*args, **kwargs)
    print(f"  [timing] assignment() took {_time.time() - _t0:.1f}s", flush=True)
    return _out


def _assignment_impl(itr, choiceset, user, routelocation, weights, meanstd28, meanstd2, member, fix_user, realtime_user, a0, inputagent, bigloop, dsize, num_tdlink_rows):



    onlylike0 = []

    onlylike1 = []



    ttt = 0


    # Set copies for the per-agent membership tests in the route-choice
    # loop below; `i in <ndarray>` scans the whole array for every agent.
    # Container values are integral agent indices, so int() preserves
    # the == membership outcomes.
    member_set = set(int(x) for x in member)

    fix_user_set = set(int(x) for x in fix_user)

    realtime_user_set = set(int(x) for x in realtime_user)



    if itr == 1:

        S = pd.read_csv('DTALite_Files/input_agent.csv')



        agent = np.column_stack([

            S.iloc[:, 0],

            S.iloc[:, 6]

        ])



        if netconfig.is_baltimore():
            # Zone-based OD matching (mirrors the MATLAB od_path_map).
            _oc = netconfig.OD_COLS
            agentOD = np.column_stack([S.iloc[:, _oc[0]], S.iloc[:, _oc[1]]])
        else:
            agentOD = np.column_stack([

                S.iloc[:, 4],

                S.iloc[:,5]

            ])



        agentpath = None



        if netconfig.is_baltimore():
            # Free-flow seed: traveltimecal falls back to length/speed
            # for any (timestamp, from, to) missing from the map, so an
            # empty table is exactly the free-flow seed.
            TDlink = np.empty((0, 4))
            TDlink_table = None
        else:
            TDlink_table = pd.read_csv('DTALite_Files/Each iteration.csv', usecols=[0, 1, 4, 5])



    else:

        T = pd.read_csv('DTALite_Files/output_agent.csv', usecols=[0, 7, 8, 9, 12, 29])
        # usecols gives 6 columns at positions 0-5 (orig cols
        # 0,7,8,9,12,29): agent_id, from/to node, departure time,
        # travel time, path. Cols 7/8 must be loaded -- the Sioux
        # Falls branch below reads the OD from them; the old
        # 4-column read left T without cols 7/8 and crashed every
        # Sioux Falls iteration >= 2.
        agent = np.column_stack([
            T.iloc[:,0],
            T.iloc[:,3],
            T.iloc[:,4]

        ])



        agentpath = T.iloc[:,5].astype(str).tolist()

        # Path -> agent indices, grouped once; the route loop below
        # looks paths up here instead of rescanning agentpath.
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:,2])



        if netconfig.is_baltimore():
            # output_agent.csv zone columns are DTALite-version-specific;
            # the OD is iteration-invariant, so take it from the input.
            _oc = netconfig.OD_COLS
            agentOD = np.array([[_r[_oc[0]], _r[_oc[1]]] for _r in inputagent])
        else:
            agentOD = np.column_stack([

                T.iloc[:,1],

                T.iloc[:,2]

            ])



        TDlink_table = pd.read_csv('DTALite_Files/iteration_LinkTDMOE.csv', usecols=[0, 1, 4, 5])



    if netconfig.is_baltimore():
        # v33 diagnostic guard (no logic change): DTALite 2017 silently
        # drops unroutable agents, so for itr > 1 `agent` (built from
        # output_agent.csv) can have fewer rows than dsize (built from
        # the input). Indexing it with range(dsize) then crashes with an
        # opaque IndexError ("index N is out of bounds"). Name the cause.
        _n_agent_rows = int(np.asarray(agent).shape[0])
        if _n_agent_rows != dsize:
            raise RuntimeError(
                "[baltimore] DTALite output has %d agents but input had "
                "%d; %d agents were dropped (likely intrazonal or "
                "unroutable paths). Converter should have excluded them; "
                "re-run build_baltimore_inputs.py with v33 and retry."
                % (_n_agent_rows, dsize, dsize - _n_agent_rows))

    if TDlink_table is not None:
        TDlink = TDlink_table.to_numpy()



    if netconfig.is_baltimore():
        _ldf = pd.read_csv('DTALite_Files/input_link.csv',
                         usecols=['from_node_id', 'to_node_id', 'length', 'free_speed'])
        link_lengths = _ldf.to_numpy()
    else:
        link_lengths = pd.read_excel('DTALite_Files/SiouxFalls_net.xlsx', sheet_name = 0, usecols = 'B:E', skiprows = 89, nrows = 76, header = None).to_numpy()



    max_node = int(np.max(link_lengths[:,0:2]))



    row_idx = link_lengths[:,0].astype(int)

    col_idx = link_lengths[:,1].astype(int)



    # Dict: (from_node, to_node) -> 1-based row index into link_lengths.
    # O(1) per lookup vs csr_matrix scalar indexing overhead.
    # Keeps first occurrence for duplicate (from,to) pairs (Baltimore
    # parallel links); 0/missing = no link.
    # v27: use cached static route arrays (computed once, not per iteration)
    link_lookup, route_length, nc = _get_static_route_arrays(choiceset, row_idx, col_idx, link_lengths)
    used_od_pairs = np.unique(agentOD, axis = 0)
    used_columns = np.arange(choiceset.shape[1])
    nrows = choiceset.shape[0]
    ncols = choiceset.shape[1]



    gas = 3



    tt = {}

    pltt = {}

    fuelcost = {}



    for col in used_columns:

        for i in range(nrows):



            path = choiceset[i, col]



            if isinstance(path, np.ndarray):

                if path.size == 0:

                    continue

                path = path.item()



            if path is None or path == "":

                continue



            # Observed travel-time branch (MATLAB assignment.m lines 117-170).

            # For itr > 1, use the observed mean/max travel times from the

            # previous DTALite run (output_agent.csv) for agents that used

            # this route at this departure minute; otherwise compute from

            # the link tables. (Mirrors fixedcomassignment()/comassignment().)

            m = 1

            agentn = []



            if itr == 1:

                m = 2

            else:

                findagent = _agentpath_index.get(path, [])



                for idx in findagent:

                    agentn.append([

                        agent[idx, 0],

                        agent[idx, 1],

                        agent[idx, 2]

                    ])



                    m += 1



                agentn = np.array(agentn)



            tt[(i, col)] = np.zeros(60)

            pltt[(i, col)] = np.zeros(60)

            fuelcost[(i, col)] = np.zeros(60)



            for k in range(60):

                dep_time = k + netconfig.TIME_START  # MATLAB: (k+359) with k = 1..60



                if m == 1:

                    # No agent used this route: compute from link tables.

                    tt_val, fc_val = traveltimecal_fastv2(

                        dep_time,

                        TDlink,

                        path,

                        link_lengths,

                        gas,

                        itr,

                        0

                    )



                    tt[(i, col)][k] = tt_val

                    pltt[(i, col)][k] = tt_val

                    fuelcost[(i, col)][k] = fc_val

                else:

                    if itr == 1:

                        ttloc = []

                    else:

                        ttloc = np.where(

                            np.floor(agentn[:, 1]) == dep_time

                        )[0]



                    if len(ttloc) == 0:

                        # No agent on this route at this minute: compute.

                        tt_val, fc_val = traveltimecal_fastv2(

                            dep_time,

                            TDlink,

                            path,

                            link_lengths,

                            gas,

                            itr,

                            0

                        )



                        tt[(i, col)][k] = tt_val

                        pltt[(i, col)][k] = tt_val

                        fuelcost[(i, col)][k] = fc_val

                    else:

                        # Observed times: mean -> tt, max -> pltt.

                        # Fuel is still computed from the link tables.

                        a = agentn[ttloc, 2]



                        tt[(i, col)][k] = np.mean(a)

                        pltt[(i, col)][k] = np.max(a)



                        _, fc_val = traveltimecal_fastv2(

                            dep_time,

                            TDlink,

                            path,

                            link_lengths,

                            gas,

                            itr,

                            0

                        )



                        fuelcost[(i, col)][k] = fc_val



    rposition = np.zeros(dsize, dtype = int)

    nchoice = np.zeros(dsize, dtype = int)

    # OD -> routelocation row indices dict. O(1) per agent vs O(n_od)
    # np.where scan. Critical for large agent counts (276k).
    _od_to_rows = {}
    for _r in range(routelocation.shape[0]):
        _key = (routelocation[_r, 0], routelocation[_r, 1])
        _od_to_rows.setdefault(_key, []).append(_r)

    for i in range(dsize):

        matches = _od_to_rows.get((agentOD[i,0], agentOD[i,1]), [])



        if len(matches) == 0:

            continue



        f = int(routelocation[matches[0], 3])



        po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)



        po = max(1, min(po, 60))

        po -= 1





        if i in fix_user_set:



            valid_routes = []



            for idx in matches:



                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                path = choiceset[route_row, route_col]



                if not isinstance(path, str):

                    continue



                valid_routes.append((route_row, route_col))



            if len(valid_routes) == 0:

                continue



            best_row, best_col = min(valid_routes, key = lambda rc: route_length[rc[0], rc[1]])



            nchoice[i] = best_row

            rposition[i] = best_col



            continue



        if i in member_set:



            available = []



            for idx in matches:

                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                if (route_row, route_col) in tt:

                    available.append(

                        (route_row, route_col)

                    )



            if len(available) == 0:

                continue



            best_row, best_col = available[0]



            current = np.array([

                route_length[best_row, best_col],

                tt[(best_row, best_col)][po],

                pltt[(best_row, best_col)][po],

                fuelcost[(best_row, best_col)][po],

                nc[best_row, best_col]

            ])



            for route_row, route_col in available[1:]:



                if choiceset[route_row, route_col] is None:

                    continue



                candidate = np.array([

                    route_length[route_row, route_col],

                    tt[(route_row, route_col)][po],

                    pltt[(route_row, route_col)][po],

                    fuelcost[(route_row, route_col)][po],

                    nc[route_row, route_col]

                ])



                diff = current - candidate



                # MATLAB weights() is 1-based; user preference IDs are 1-based

                uid = int(user[i,1]) - 1



                if int(user[i,1]) < 16650:

                    # Dataset28 distribution: no standardization

                    bscale = diff

                else:

                    # Dataset 2 distribution: standardize with meanstd2

                    bscale = (

                        diff - meanstd2[0, :]

                    ) / meanstd2[1, :]



                utility = (

                    np.dot(

                        bscale,

                        weights[uid, :5]

                    )

                    + weights[uid, 5]

                )



                choice = (

                    0 if abs(utility-1) > abs(utility + 1) else 1

                )



                if choice == 0:

                    current = candidate

                    best_row = route_row

                    best_col = route_col



            nchoice[i] = best_row

            rposition[i] = best_col



        if i in realtime_user_set:



            available = []



            for idx in matches:

                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                if (route_row, route_col) in tt:

                    available.append(

                        (route_row, route_col)

                    )



            if len(available) == 0:

                continue



            best_row, best_col = available[0]



            nchoice[i] = best_row

            rposition[i] = best_col





    phase = 6

    phlength = 60 / phase



    final_choice = []

    final_rposition = []

    _phase_aids = []  # agent IDs in phase-concatenation order




    for subitr in range(1, phase + 1):



        (

            ite_choice,

            updaterposition,

            tt,

            inform,

            check

        ) = realtimeassignment_fast(

            subitr,

            itr,

            choiceset,

            routelocation,

            phlength,

            realtime_user,

            nchoice,

            rposition,

            bigloop,

            dsize,

            num_tdlink_rows

        )



        final_choice.extend(ite_choice)

        final_rposition.extend(updaterposition)

        # check is p_agent with agent IDs in column 0
        _phase_aids.extend(int(v) for v in np.asarray(check)[:, 0])




    # Reorder phase-concatenated results to file-row order.
    # _phase_aids holds agent IDs, NOT row positions: with sampled
    # demand the IDs are sparse (e.g. 26701 in a 200-agent file), so
    # indexing the row-length _rc/_rr by agent ID writes one agent's
    # choice into another agent's row (and silently drops IDs >=
    # dsize). Map each agent ID to its file row first, exactly as
    # comassignment does below. Init from nchoice/rposition so any
    # agent missing from phases keeps its value.
    _rc = [int(v) for v in np.asarray(nchoice).reshape(-1)]
    _rr = [int(v) for v in np.asarray(rposition).reshape(-1)]
    _aid_to_row = {float(_r[0]): _i for _i, _r in enumerate(inputagent)}
    for _k in range(len(final_choice)):
        _row = _aid_to_row.get(float(_phase_aids[_k]))
        if _row is None:
            continue
        _rc[_row] = int(final_choice[_k])
        _rr[_row] = int(final_rposition[_k])
    final_choice = _rc
    final_rposition = _rr





    return (

        np.asarray(final_choice, dtype=int).reshape(-1),

        np.asarray(final_rposition, dtype=int).reshape(-1),

        nchoice,

        rposition,

        ttt

        )





def fixedcomassignment(

    itr,

    choiceset,

    routelocation,

    nchoice,

    rposition,

    weights,

    meanstd28,

    meanstd2,

    user,

    fix_user,

    dsize,

    num_tdlink_rows

):



    onlylike0 = []

    onlylike1 = []



    ttt = 0



    # ============================================================

    # Read agent data

    # ============================================================



    if itr == 1:

        S = pd.read_csv("DTALite_Files/input_agent_initial.csv")



        agent = np.zeros((len(S), 2))

        agent[:, 0] = S.iloc[:, 0]      # agent id

        agent[:, 1] = S.iloc[:, 6]      # departure time



        if netconfig.is_baltimore():
            # Zone-keyed choice sets: match on zone IDs, not nodes.
            _oc = netconfig.OD_COLS
            agentOD = np.column_stack([

                S.iloc[:, _oc[0]],

                S.iloc[:, _oc[1]]

            ])
        else:
            agentOD = np.column_stack([

                S.iloc[:, 4],

                S.iloc[:, 5]

            ])



        agentpath = []



    else:

        T = pd.read_csv("DTALite_Files/output_agent.csv")



        agent = np.zeros((len(T), 3))

        agent[:, 0] = T.iloc[:, 0]      # agent id

        agent[:, 1] = T.iloc[:, 9]      # departure time

        agent[:, 2] = T.iloc[:, 12]     # travel time



        agentpath = T.iloc[:, 29].tolist()

        # Path -> agent indices, grouped once (see _group_agent_paths).
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:, 2])



        if netconfig.is_baltimore():
            # Zone-keyed choice sets: the DTALite output layout
            # carries the zone IDs at cols 5/6 (nodes at 7/8 never
            # match a zone pair).
            agentOD = np.column_stack([

                T.iloc[:, 5],

                T.iloc[:, 6]

            ])
        else:
            agentOD = np.column_stack([

                T.iloc[:, 7],

                T.iloc[:, 8]

            ])



    # ============================================================

    # Read time-dependent link performance

    # ============================================================



    if netconfig.is_baltimore() and itr == 1:
        df = None  # free-flow seed
    elif itr == 1:

        df = pd.read_csv("DTALite_Files/Each iteration.csv")



    else:

        df = pd.read_csv("DTALite_Files/output_LinkTDMOE.csv")



    if df is None:
        TDlink = np.empty((0, 4))
    else:
        TDlink = np.column_stack([

            df.iloc[:num_tdlink_rows, 0],   # from node

            df.iloc[:num_tdlink_rows, 1],   # to node

            df.iloc[:num_tdlink_rows, 4],   # timestamp

            df.iloc[:num_tdlink_rows, 5],   # travel time

        ])



    # ============================================================

    # Route attributes (distance + intersections)

    # ============================================================



    gas = 3.0


    

    # MATLAB reads the link table as xlsread('SiouxFalls_net',1,'B90:E165'):
    # (from_node, to_node, length, speed). The 4th column is required
    # by traveltimecal_fastv2.
    if netconfig.is_baltimore():
        _ldf = pd.read_csv('DTALite_Files/input_link.csv',
                         usecols=['from_node_id', 'to_node_id', 'length', 'free_speed'])
        length_data = _ldf.to_numpy()
    else:
        length_data = pd.read_excel(
            'DTALite_Files/SiouxFalls_net.xlsx', sheet_name = 0,
            usecols = 'B:E', skiprows = 89, nrows = 76, header = None
        ).to_numpy()



    max_node = int(np.max(length_data[:,0:2]))



    row_idx = length_data[:, 0].astype(int)

    col_idx = length_data[:,1].astype(int)

    # Dict: (from_node, to_node) -> 1-based row index into length_data.
    # O(1) per lookup vs csr_matrix scalar indexing overhead.
    # Keeps first occurrence for duplicate (from,to) pairs (Baltimore
    # parallel links); 0/missing = no link.
    link_lookup = {}
    for _i, (_u, _v) in enumerate(zip(row_idx, col_idx)):
        _key = (int(_u), int(_v))
        if _key not in link_lookup:
            link_lookup[_key] = _i + 1



    num_routes = len(choiceset)

    num_columns = len(choiceset[0])



    len_mat = np.zeros((num_routes, num_columns))

    nc = np.zeros((num_routes, num_columns))



    for h in range(num_columns):



        for i in range(num_routes):



            path = choiceset[i, h]



            if (

                path is None

                or (isinstance(path, np.ndarray) and path.size == 0)

                or path == ""

            ):

                continue



            nodes = [int(x) for x in path.split(';') if x.strip()]



            if len(nodes) < 2:

                continue



            for n1, n2 in zip(nodes[:-1], nodes[1:]):

                if (0 < n1 <= max_node and 0 < n2 <= max_node):

                    link_idx = link_lookup.get((n1, n2), 0)



                    if link_idx > 0:

                        len_mat[i, h] += length_data[link_idx-1,2]



            nc[i, h] = len(nodes) - 1



    # ============================================================

    # Travel time, planning time, fuel cost

    # ============================================================



    tt = {}

    pltt = {}

    fuelcost = {}



    for h in range(num_columns):



        for i in range(num_routes):



            path = choiceset[i, h]



            if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":

                continue

            m = 1

            agentn = []



            if itr == 1:



                m = 2



            else:



                findagent = _agentpath_index.get(path, [])



                for idx in findagent:



                    agentn.append([

                        agent[idx, 0],

                        agent[idx, 1],

                        agent[idx, 2]

                    ])



                    m += 1



                agentn = np.array(agentn)



            tt[(i, h)] = np.zeros(60)

            pltt[(i, h)] = np.zeros(60)

            fuelcost[(i, h)] = np.zeros(60)



            for k in range(60):



                dep_time = k + netconfig.TIME_START  # MATLAB: (k+359) with k=1..60



                if m == 1:



                    tt_val, fc_val = traveltimecal_fastv2(

                        dep_time,

                        TDlink,

                        path,

                        length_data,

                        gas,

                        itr,

                        0

                    )



                    tt[(i, h)][k] = tt_val

                    pltt[(i, h)][k] = tt_val

                    fuelcost[(i, h)][k] = fc_val



                else:



                    if itr == 1:

                        ttloc = []



                    else:



                        ttloc = np.where(

                            np.floor(agentn[:, 1]) == dep_time

                        )[0]



                    if len(ttloc) == 0:



                        tt_val, fc_val = traveltimecal_fastv2(

                            dep_time,

                            TDlink,

                            path,

                            length_data,

                            gas,

                            itr,

                            0

                        )



                        tt[(i, h)][k] = tt_val

                        pltt[(i, h)][k] = tt_val

                        fuelcost[(i, h)][k] = fc_val



                    else:



                        a = agentn[ttloc, 2]



                        tt[(i, h)][k] = np.mean(a)

                        pltt[(i, h)][k] = np.max(a)



                        _, fc_val = traveltimecal_fastv2(

                            dep_time,

                            TDlink,

                            path,

                            length_data,

                            gas,

                            itr,

                            0

                        )



                        fuelcost[(i, h)][k] = fc_val



    # ============================================================

    # Route choice assignment

    # ============================================================



    fix_user_set = set(fix_user)



    for i in range(dsize):



        if i in fix_user_set:



            ff = np.where(

                (routelocation[:, 0] == agentOD[i, 0]) &

                (routelocation[:, 1] == agentOD[i, 1])

            )[0]



            po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)

            po = max(1, min(po, 300))

            po -= 1



            available = []



            for idx in ff:

                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                if (route_row, route_col) in tt:

                    available.append((route_row, route_col))



            if len(available) == 0:

                continue



            best_row, best_col = available[0]



            b1 = np.array([

                len_mat[best_row, best_col],

                float(tt[(best_row,best_col)][po]),

                float(pltt[(best_row, best_col)][po]),

                float(fuelcost[(best_row, best_col)][po]),

                nc[best_row,best_col]

            ])



            for route_row, route_col in available[1:]:

                if(

                    choiceset[route_row,route_col] is None or

                    choiceset[route_row, route_col] == ""

                ):

                    continue



                b0 = np.array([

                    len_mat[route_row, route_col],

                    float(tt[(route_row, route_col)][po]),

                    float(pltt[(route_row,route_col)][po]),

                    float(fuelcost[(route_row,route_col)][po]),

                    nc[route_row,route_col]

                ])



                b = b1 - b0



                if i in onlylike1:

                    choice = 0



                elif i in onlylike0:

                    choice = 1



                else:



                    if user[i, 1] < 16650:



                        bscale = b.copy()



                        # MATLAB weights() is 1-based; user preference IDs are 1-based

                        uid = int(user[i, 1]) - 1



                        ojvalue = np.sum(

                            bscale *

                            weights[uid, :5]

                        )



                    else:



                        bscale = (

                            b - meanstd2[0, :]

                        ) / meanstd2[1, :]



                        uid = int(user[i, 1]) - 1



                        ojvalue = np.sum(

                            bscale *

                            weights[uid, :5]

                        )



                    if abs(ojvalue - 1) > abs(ojvalue + 1):

                        choice = 0

                    else:

                        choice = 1



                if choice == 0:

                    b1 = b0

                    best_row = route_row

                    best_col = route_col



            nchoice[i] = best_row

            rposition[i] = best_col



    return nchoice, rposition

    

def comassignment(

    itr,

    choiceset,

    user,

    routelocation,

    weights,

    meanstd28,

    meanstd2,

    member,

    fix_user,

    realtime_user,

    a0,

    inputagent,

    bigloop,

    dsize,

    num_tdlink_rows,

    engine=None,

):

    import numpy as np

    import pandas as pd

    import scipy.io

    import os

    _engine = _engine_mod.resolve(engine)



    onlylike0 = []

    onlylike1 = []



    ttt = 0


    # Set copy for the per-agent membership test in the loop below;
    # `i in <ndarray>` scans the whole array for every agent.
    # Container values are integral agent indices, so int() preserves
    # the == membership outcomes.
    member_set = set(int(x) for x in member)



    # ------------------------------------------------------------------

    # Read agent files

    # ------------------------------------------------------------------

    if itr == 1:

        S = pd.read_csv("DTALite_Files/input_agent.csv")



        agent = np.zeros((len(S), 2))

        agent[:, 0] = S.iloc[:, 0]      # agent id

        agent[:, 1] = S.iloc[:, 6]      # departure time



        if netconfig.is_baltimore():
            # Baltimore choice sets are keyed by zone; node IDs never
            # match them, so the OD comes from the zone columns.
            _oc = netconfig.OD_COLS
            agentOD = np.column_stack(

                [S.iloc[:, _oc[0]].to_numpy(), S.iloc[:, _oc[1]].to_numpy()]

            )
        else:
            agentOD = np.column_stack(

                [S.iloc[:, 4].to_numpy(), S.iloc[:, 5].to_numpy()]

            )



    elif itr == 100:

        T = pd.read_csv("DTALite_Files/UOinfor_agent.csv", usecols=[0, 7, 8, 9, 12, 29])



        agent = np.zeros((len(T), 3))

        agent[:, 0] = T.iloc[:, 0]

        agent[:, 1] = T.iloc[:, 3]

        agent[:, 2] = T.iloc[:, 4]



        agentpath = T.iloc[:, 5].tolist()

        # Path -> agent indices, grouped once (see _group_agent_paths).
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:, 2])



        if netconfig.is_baltimore():
            # Zone OD from the input (iteration-invariant; mirrors
            # _assignment_impl -- output zone columns are
            # DTALite-version-specific, node cols never match).
            _oc = netconfig.OD_COLS
            agentOD = np.array([[_r[_oc[0]], _r[_oc[1]]] for _r in inputagent])
        else:
            agentOD = np.column_stack(

                [T.iloc[:, 1].to_numpy(), T.iloc[:, 2].to_numpy()]

            )



    else:

        T = pd.read_csv("DTALite_Files/output_agent.csv")



        agent = np.zeros((len(T), 3))

        agent[:, 0] = T.iloc[:, 0]

        agent[:, 1] = T.iloc[:, 9]

        agent[:, 2] = T.iloc[:, 12]



        agentpath = T.iloc[:, 29].tolist()

        # Path -> agent indices, grouped once (see _group_agent_paths).
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:, 2])



        if netconfig.is_baltimore():
            # Zone OD from the input (iteration-invariant; mirrors
            # _assignment_impl -- output zone columns are
            # DTALite-version-specific, node cols never match).
            _oc = netconfig.OD_COLS
            agentOD = np.array([[_r[_oc[0]], _r[_oc[1]]] for _r in inputagent])
        else:
            agentOD = np.column_stack(

                [T.iloc[:, 7].to_numpy(), T.iloc[:, 8].to_numpy()]

            )



    # ------------------------------------------------------------------

    # Read TD Link Data

    # ------------------------------------------------------------------

    if netconfig.is_baltimore() and itr == 1:
        tdfile = None  # free-flow seed
    elif itr == 1:

        tdfile = "DTALite_Files/Each iteration.csv"

    elif itr == 100:

        tdfile = "DTALite_Files/UOinfor_LinkTDMOE.csv"

    else:

        tdfile = "DTALite_Files/output_LinkTDMOE.csv"



    TD = None if tdfile is None else pd.read_csv(tdfile, usecols=[0, 1, 4, 5])



    TDlink = (np.empty((0, 4)) if TD is None else np.column_stack(

            [

                TD.iloc[:num_tdlink_rows, 0],

                TD.iloc[:num_tdlink_rows, 1],

                TD.iloc[:num_tdlink_rows, 2],

                TD.iloc[:num_tdlink_rows, 3],

            ]

        ))



    # ------------------------------------------------------------------

    # Route attributes

    # ------------------------------------------------------------------

    gas = 3.0


    

    # MATLAB reads the link table as xlsread('SiouxFalls_net',1,'B90:E165'):
    # (from_node, to_node, length, speed). The 4th column is required
    # by traveltimecal_fastv2.
    if netconfig.is_baltimore():
        _ldf = pd.read_csv('DTALite_Files/input_link.csv',
                         usecols=['from_node_id', 'to_node_id', 'length', 'free_speed'])
        length_data = _ldf.to_numpy()
    else:
        length_data = pd.read_excel(
            'DTALite_Files/SiouxFalls_net.xlsx', sheet_name = 0,
            usecols = 'B:E', skiprows = 89, nrows = 76, header = None
        ).to_numpy()



    n_routes, n_ods = choiceset.shape



    route_len = np.zeros((n_routes, n_ods))

    nc = np.zeros((n_routes, n_ods))



    for h in range(n_ods):

        for i in range(n_routes):



            path = choiceset[i, h]



            if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":

                continue



            nodes = [

                int(x)

                for x in path.split(";")

                if x.strip() != ""

            ]



            for j in range(len(nodes) - 1):

                mask = (

                    (length_data[:, 0] == nodes[j])

                    &

                    (length_data[:, 1] == nodes[j + 1])

                )



                idx = np.where(mask)[0]



                if len(idx) > 0:

                    route_len[i, h] += length_data[idx[0], 2]



            nc[i, h] = len(nodes) - 1



    # ------------------------------------------------------------------

    # Travel times

    # ------------------------------------------------------------------

    tt = {}

    pltt = {}

    fuelcost = {}



    for h in range(n_ods):

        for i in range(n_routes):



            path = choiceset[i, h]



            if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":

                continue



            m = 1

            agentn = np.empty((0, 3))



            if itr == 1:

                m = 2



            else:

                matches = _agentpath_index.get(path, [])



                rows = []



                for idx in matches:

                    rows.append(

                        [

                            agent[idx, 0],

                            agent[idx, 1],

                            agent[idx, 2],

                        ]

                    )



                if len(rows) > 0:

                    agentn = np.array(rows)

                    m = len(rows) + 1



            tt[(i, h)] = np.zeros(60)

            pltt[(i, h)] = np.zeros(60)

            fuelcost[(i, h)] = np.zeros(60)



            for k in range(60):



                current_time = k + netconfig.TIME_START



                if m == 1:



                    travel_time, fuel = traveltimecal_fastv2(

                        current_time,

                        TDlink,

                        path,

                        length_data,

                        gas,

                        itr,

                        0,

                    )



                    tt[(i, h)][k] = travel_time

                    pltt[(i, h)][k] = travel_time

                    fuelcost[(i, h)][k] = fuel



                else:



                    if itr == 1:

                        ttloc = []

                    else:

                        ttloc = np.where(

                            np.floor(agentn[:, 1]) == current_time

                        )[0]



                    if len(ttloc) == 0:



                        travel_time, fuel = traveltimecal_fastv2(

                            current_time,

                            TDlink,

                            path,

                            length_data,

                            gas,

                            itr,

                            0,

                        )



                        tt[(i, h)][k] = travel_time

                        pltt[(i, h)][k] = travel_time

                        fuelcost[(i, h)][k] = fuel



                    else:



                        observed_tt = agentn[ttloc, 2]



                        tt[(i, h)][k] = np.mean(observed_tt)

                        pltt[(i, h)][k] = np.max(observed_tt)



                        _, fuel = traveltimecal_fastv2(

                            current_time,

                            TDlink,

                            path,

                            length_data,

                            gas,

                            itr,

                            0,

                        )



                        fuelcost[(i, h)][k] = fuel



    # ------------------------------------------------------------------

    # Initial route assignment

    # ------------------------------------------------------------------

    rposition = np.zeros(dsize, dtype=int)

    nchoice = np.zeros(dsize, dtype=int)



    for i in range(dsize):



        ff = np.where(

            (routelocation[:, 0] == agentOD[i, 0])

            &

            (routelocation[:, 1] == agentOD[i, 1])

        )[0]



        po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)

        po = max(1, min(po, 300))

        po -= 1



        available = []



        for idx in ff:

            route_row = int(routelocation[idx, 4])

            route_col = int(routelocation[idx, 3])



            if (route_row, route_col) in tt:

                available.append((route_row, route_col))



        if len(available) == 0:

            continue



        best_row, best_col = available[0]



        nchoice[i] = best_row

        rposition[i] = best_col



        if i in member_set:



            best_row, best_col = available[0]



            b1 = np.array([

                route_len[best_row, best_col],

                float(tt[(best_row, best_col)][po]),

                float(pltt[(best_row, best_col)][po]),

                float(fuelcost[(best_row, best_col)][po]),

                nc[best_row, best_col]

            ])



            for route_row, route_col in available:

                if (

                    choiceset[route_row, route_col] is None or

                    choiceset[route_row, route_col] == ""

                ):

                    continue



                b0 = np.array([



                    route_len[route_row, route_col],

                    float(tt[(route_row, route_col)][po]),

                    float(pltt[(route_row, route_col)][po]),

                    float(fuelcost[(route_row, route_col)][po]),

                    nc[route_row, route_col]

                ])



                b = b1 - b0



                if i in onlylike1:

                    choice = 0



                elif i in onlylike0:

                    choice = 1



                else:



                    if user[i, 1] < 16650:



                        bscale = b.copy()



                        # MATLAB weights() is 1-based; user preference IDs are 1-based

                        uid = int(user[i, 1]) - 1



                        ojvalue = np.sum(

                            bscale * weights[uid, :5]

                        )



                    else:



                        bscale = (

                            b - meanstd2[0, :]

                        ) / meanstd2[1, :]



                        uid = int(user[i, 1]) - 1



                        ojvalue = np.sum(

                            bscale * weights[uid, :5]

                        )



                    if abs(ojvalue - 1) > abs(ojvalue + 1):

                        choice = 0

                    else:

                        choice = 1



                if choice != 1:

                    b1 = b0

                    best_row = route_row

                    best_col = route_col



            nchoice[i] = best_row

            rposition[i] = best_col



    # ------------------------------------------------------------------

    # Fixed-route users

    # ------------------------------------------------------------------

    nchoice, rposition = fixedcomassignment(

        1,

        choiceset,

        routelocation,

        nchoice,

        rposition,

        weights,

        meanstd28,

        meanstd2,

        user,

        fix_user,

        dsize,

        num_tdlink_rows,

    )





    # ------------------------------------------------------------------

    # Real-time assignment process

    # ------------------------------------------------------------------

    phase = 6

    phlength = 60 / phase



    final_choice = np.zeros(dsize)

    final_rposition = np.zeros(dsize)

    final_pre_choice = np.zeros(dsize)



    # File-row indices of the agents processed so far, in phase
    # order (parallel to final_choice). Filled in per phase below.
    _all_phase_rows = []
    _phase_row_index = None

    for subitr in range(1, phase + 1):



        p_agent = a0[a0[:, 0] <= (netconfig.TIME_START + phlength * subitr)]

        p_agent = p_agent[

            ((netconfig.TIME_START + phlength * (subitr - 1)) < p_agent[:, 0]) | ((subitr == 1) & (p_agent[:, 0] == netconfig.TIME_START))

        ]



        (

            ite_choice,

            updaterposition,

            tt,

            b,

            p_agent,

            pre_choice

        ) = comrealtimeassignment(

            subitr,

            itr,

            choiceset,

            routelocation,

            phlength,

            realtime_user,

            nchoice,

            rposition,

            weights,

            meanstd28,

            meanstd2,

            user,

            bigloop,

            dsize,

            num_tdlink_rows,

        )



        if subitr == 1:



            final_choice = np.asarray(ite_choice)

            final_rposition = np.asarray(updaterposition)

            final_pre_choice = np.asarray(pre_choice)



            x = 0



        else:



            x = len(final_choice)



            final_choice = np.concatenate(

                [final_choice, np.asarray(ite_choice)]

            )



            final_rposition = np.concatenate(

                [final_rposition, np.asarray(updaterposition)]

            )



            final_pre_choice = np.concatenate(

                [final_pre_choice, np.asarray(pre_choice)]

            )



        # Map this phase's agents to file rows by agent_id. p_agent
        # arrives in file order within the window, but final_choice
        # is phase-grouped, so prefix positions do NOT line up with
        # file rows unless the input file happens to be sorted by
        # departure time. Place by identity, not by position.
        if _phase_row_index is None:
            _phase_row_index = {float(_r[0]): _i for _i, _r in enumerate(inputagent)}
        _phase_rows = []
        for _aid in p_agent[:, 0]:
            _row = _phase_row_index.get(float(_aid))
            if _row is None:
                raise RuntimeError(
                    "comassignment phase %d: agent %s not found in inputagent" % (subitr, _aid))
            _phase_rows.append(_row)
        _all_phase_rows.extend(_phase_rows)
        for _k, _row in enumerate(_phase_rows):
            _path = choiceset[int(ite_choice[_k]), int(updaterposition[_k])]
            if isinstance(_path, list):
                _path = _path[0]
                raise SystemExit
            elif isinstance(_path, np.ndarray):
                _path = _path.flat[0]
                raise SystemExit
            if not is_background_agent(inputagent[_row][0]):
                inputagent[_row][11] = str(_path)
            # else: frozen background -- inputagent[_row][11]
            # keeps the given path. The row still joins
            # _all_phase_rows below, so DTALite simulates it
            # and it still loads the links.
        if os.path.exists("DTALite_Files/input_agent.csv"):
            os.remove("DTALite_Files/input_agent.csv")
        # The phase file holds the agents processed so far (all phases
        # up to this one), in file order: same count as the old prefix
        # write, but the right agents with the right paths.
        _processed = sorted(set(_all_phase_rows))
        final_inputagent = [inputagent[_i] for _i in _processed]
        df = pd.DataFrame(
            final_inputagent,
            columns=[
                "agent_id",
                "tour_id",
                "from_zone_id",
                "to_zone_id",
                "from_origin_node_id",
                "to_destination_node_id",
                "departure_time_in_min",
                "demand_type",
                "PCE",
                "information_type",
                "vehicle_age",
                "path_node_sequence",
                "vehicle_type",
                "pricing_type",
                "value_of_time"
            ],
        )
        df.to_csv("DTALite_Files/input_agent.csv", index=False)
        # DTALite's own stop messages used to go to DEVNULL, which is
        # how a mid-assignment exit(0) stayed invisible. Keep this
        # phase's stdout/stderr in a log file next to the outputs.
        _phase_log = "DTALite_Files/dtalite_comassignment_phase%d.log" % subitr
        if _engine == "pysim":
            with open(_phase_log, "w") as _lf:
                _engine_mod.run_pysim(
                    "DTALite_Files", _dtalite_timeout(),
                    "comassignment phase %d" % subitr, stdout=_lf)
        else:
            try:
                with open(_phase_log, "w") as _lf:
                    subprocess.run(
                        [r"DTALite_Files/DTALite.exe"], cwd = 'DTALite_Files', check = True,
                        stdin=subprocess.DEVNULL, timeout=_dtalite_timeout(),
                        stdout=_lf, stderr=subprocess.STDOUT,
                    )
            except subprocess.TimeoutExpired:
                kill_dtalite_leftovers()
                raise RuntimeError(
                    f"DTALite.exe timed out after {_dtalite_timeout()}s in comassignment phase {subitr}")
        check_dtalite_outputs("comassignment phase %d" % subitr, _phase_log)

        sanitize_dtalite_outputs()



    return (

        final_choice,

        final_rposition,

        tt,

        ttt,

        b,

        final_pre_choice,
        _all_phase_rows

    )

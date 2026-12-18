"""Self-test for the v1.2 frozen-background fix (no DTALite engine).

Builds a 25-agent synthetic Baltimore demand (20 internal agents with
IDs 1..20 departing 1020-1077, 3 EE agents with IDs 60,000,001..03
departing 960/1020/1080, 2 warmup agents with IDs 70,000,001..02
departing 960/1000) with known template paths and a tiny 2-OD choice
set, then exercises the real v1.2 code paths with the engine and the
assignment internals stubbed where a DTALite call would be needed.

Checks:
  1. ID-band helpers agree across all eight edited modules.
  2. dividerand (msa, msa_ue, mpr_aggregate) splits internal rows only.
  3. msa() end-to-end (mocked assignment/comassignment/engine):
     background paths byte-identical to the template after the predict
     and actual phases; internal paths follow the mocked choices.
  4. msa_ue() end-to-end (same mocks + ue_routes.csv).
  5. comassignment() end-to-end (real code, stubbed engine only): the
     EE agent departing 1080 sits in phase 6 and must keep its template
     path in both inputagent and the phase input_agent.csv.
  6. preference_reaction.main() end-to-end (stubbed engine only): no
     crash on 960-1019 departures; satisfaction/vehicle-hours count
     internal agents only; background paths unchanged.
  7. scenarios_realtime.assign_paths freezes background agents.
  8. scenarios_ue.vehicle_hours / scenarios_realtime.read_vehicle_hours
     count internal agents only and report background completions.
  9. wholerunner.proposed_metrics / generate_proposed_summary count
     internal agents only and report background completions.
 10. mpr_aggregate.analyze_bigloop: internal-only n_agents, guided set
     identical to msa.dividerand on internal rows.

Run from this directory:  python3 test_frozen_background.py
Exit code 0 = all checks pass. Writes test_frozen_background.log next
to this script with the same output.
"""

import csv
import io
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import netconfig

netconfig.configure("baltimore")

import msa as msa_mod
import msa_ue as msa_ue_mod
import assignment as assignment_mod
import preference_reaction as pr_mod
import scenarios_ue as ue_mod
import scenarios_realtime as rt_mod
import wholerunner as wr_mod
import mpr_aggregate as mpr_mod
import engine as engine_mod

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name
          + ((" -- " + str(detail)) if detail else ""), flush=True)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
AGENT_COLS = ["agent_id", "tour_id", "from_zone_id", "to_zone_id",
              "from_origin_node_id", "to_destination_node_id",
              "departure_time_in_min", "demand_type", "PCE",
              "information_type", "vehicle_age", "path_node_sequence",
              "vehicle_type", "pricing_type", "value_of_time"]

# (agent_id, from_zone, to_zone, departure, template path)
AGENTS = []
for _i in range(1, 21):
    _oz, _dz = (1, 2) if _i % 2 == 1 else (2, 1)
    AGENTS.append((_i, _oz, _dz, 1020 + (_i - 1) * 3, ""))
AGENTS += [
    (60000001, 1, 2, 960, "1;5;2;"),
    (60000002, 2, 1, 1020, "2;6;1;"),
    (60000003, 1, 2, 1080, "1;6;2;"),
    (70000001, 1, 2, 960, "1;5;2;"),
    (70000002, 2, 1, 1000, "2;6;1;"),
]
INTERNAL_IDS = [a[0] for a in AGENTS if a[0] < 60000000]
EE_IDS = [a[0] for a in AGENTS if 60000000 <= a[0] < 70000000]
WU_IDS = [a[0] for a in AGENTS if a[0] >= 70000000]
TEMPLATE_PATH = {a[0]: a[4] for a in AGENTS}
DEPARTURE = {a[0]: a[3] for a in AGENTS}
OD = {a[0]: (a[1], a[2]) for a in AGENTS}

CHOICE_DICT = {(1, 2): [[1, 5, 2], [1, 6, 2]],
               (2, 1): [[2, 5, 1], [2, 6, 1]]}
ROUTE = {(1, 2): ["1;5;2;", "1;6;2;"], (2, 1): ["2;5;1;", "2;6;1;"]}

LINKS = [(1, 5), (5, 2), (1, 6), (6, 2),
         (2, 5), (5, 1), (2, 6), (6, 1)]


def agent_rows():
    rows = []
    for aid, oz, dz, dep, path in AGENTS:
        rows.append([aid, 0, oz, dz, oz, dz, dep, 1, 1, 0, 0, path, 1, 0, 0])
    return rows


def write_agent_csv(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(AGENT_COLS)
        w.writerows(agent_rows())


def write_link_csv(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["from_node_id", "to_node_id", "length", "free_speed"])
        for a, b in LINKS:
            w.writerow([a, b, 1.0, 60.0])


def write_tdmoe_csv(path):
    # Six columns: the (from, to, timestamp, tt) readers take usecols
    # [0, 1, 4, 5] by position, while read_link_times matches the same
    # four names.
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["from_node_id", "to_node_id", "c2", "c3",
                    "timestamp_in_min", "travel_time_in_min"])
        for a, b in LINKS:
            w.writerow([a, b, 0, 0, 1020, 1.0])


def write_xlsx(path):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "weights"
    for c, v in enumerate([-2.73, -2.68, 2.05, -0.31, 6.0], start=1):
        ws.cell(row=2, column=c, value=v)
    for c, v in enumerate([1.59, 3.72, 3.07, 0.37, 6.46], start=1):
        ws.cell(row=3, column=c, value=v)
    for c in range(8, 13):
        ws.cell(row=2, column=c, value=0.0)
        ws.cell(row=3, column=c, value=0.0 if c != 11 else 1.0)
    for c, v in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.0], start=10):
        ws.cell(row=6, column=c, value=v)
    wb.save(path)


def write_output_agent_30col(path, tt_by_band):
    """30-column agent file: col 0 agent_id, col 9 departure_time_in_min,
    col 12 travel_time_in_min, col 29 path_node_sequence."""
    header = ["agent_id"] + ["c%d" % i for i in range(1, 9)]
    header += ["departure_time_in_min", "c10", "c11", "travel_time_in_min"]
    header += ["c%d" % i for i in range(13, 29)]
    header += ["path_node_sequence"]
    assert len(header) == 30
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(header)
        for aid, oz, dz, dep, path in AGENTS:
            band = ("wu" if aid >= 70000000 else
                    "ee" if aid >= 60000000 else "int")
            row = [aid] + [0] * 8 + [dep, 0, 0, tt_by_band[band]]
            row += [0] * 16
            # guidance-run path: internal take choice-set route 0,
            # background keep the template path
            if band == "int":
                p = ROUTE[(oz, dz)][0]
            else:
                p = path
            row += [p]
            w.writerow(row)


def write_uo_linktdmoe_csv(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["from_node_id", "to_node_id", "c2", "c3",
                    "timestamp_in_min", "travel_time_in_min"])
        for a, b in LINKS:
            w.writerow([a, b, 0, 0, 1020, 1.0])


def write_engine_outputs(data_dir):
    """Fake DTALite outputs a stubbed engine run leaves behind."""
    write_output_agent_30col(
        os.path.join(data_dir, "output_agent.csv"),
        {"int": 10.0, "ee": 20.0, "wu": 30.0})
    write_tdmoe_csv(os.path.join(data_dir, "output_LinkTDMOE.csv"))
    with open(os.path.join(data_dir, "output_LinkMOE.csv"), "w",
              newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["from_node_id", "to_node_id", "total_link_volume"])
        for a, b in LINKS:
            w.writerow([a, b, 10])


def make_data_dir(root):
    d = os.path.join(root, "DTALite_Files")
    os.makedirs(d, exist_ok=True)
    write_agent_csv(os.path.join(d, "input_agent_initial.csv"))
    write_agent_csv(os.path.join(d, "input_agent.csv"))
    with open(os.path.join(d, "choice_sets.pkl"), "wb") as f:
        pickle.dump(CHOICE_DICT, f)
    with open(os.path.join(d, "agent_weights.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["agent_id", "pref"])
        for aid in INTERNAL_IDS:
            w.writerow([aid, 1])
    write_link_csv(os.path.join(d, "input_link.csv"))
    write_xlsx(os.path.join(d, "SiouxFalls_net.xlsx"))
    write_tdmoe_csv(os.path.join(d, "output_LinkTDMOE.csv"))
    write_output_agent_30col(
        os.path.join(d, "output_agent.csv"),
        {"int": 10.0, "ee": 20.0, "wu": 30.0})
    write_uo_linktdmoe_csv(os.path.join(d, "UOinfor_LinkTDMOE.csv"))
    write_output_agent_30col(
        os.path.join(d, "UOinfor_agent.csv"),
        {"int": 10.0, "ee": 20.0, "wu": 30.0})
    return d


# ---------------------------------------------------------------------------
# 1. ID-band helpers agree across all eight edited modules
# ---------------------------------------------------------------------------
def test_helpers():
    mods = [msa_mod, msa_ue_mod, assignment_mod, pr_mod, ue_mod, rt_mod,
            wr_mod, mpr_mod]
    ids = [a[0] for a in AGENTS]
    for m in mods:
        n_int, n_ee, n_wu = m.count_agent_bands(ids)
        check("helpers %s: bands (20,3,2)" % m.__name__,
              (n_int, n_ee, n_wu) == (20, 3, 2),
              (n_int, n_ee, n_wu))
        check("helpers %s: boundaries" % m.__name__,
              (not m.is_background_agent(59999999)
               and m.is_background_agent(60000000)
               and m.is_background_agent(69999999)
               and m.is_background_agent(70000000)
               and m.agent_band(1) == "internal"
               and m.agent_band(60000001) == "ee"
               and m.agent_band(70000001) == "warmup"))


# ---------------------------------------------------------------------------
# 2. dividerand splits internal rows only
# ---------------------------------------------------------------------------
def test_dividerand():
    internal_rows = np.arange(20)
    for m in (msa_mod, msa_ue_mod):
        member, rt, fix = m.dividerand(internal_rows, 0.5, 0.2, 0.3, seed=1)
        got = set(int(x) for x in list(member) + list(rt) + list(fix))
        check("dividerand %s: internal only, sizes 10/4/6" % m.__name__,
              got == set(range(20))
              and len(member) == 10 and len(rt) == 4 and len(fix) == 6,
              (len(member), len(rt), len(fix)))
    member, rt, fix = mpr_mod.dividerand(range(20), 0.5, 0.2, 0.3, seed=1)
    got = member | rt | fix
    check("dividerand mpr_aggregate: internal only, sizes 10/4/6",
          got == set(range(20))
          and len(member) == 10 and len(rt) == 4 and len(fix) == 6,
          (len(member), len(rt), len(fix)))


# ---------------------------------------------------------------------------
# Shared mocks for the msa / msa_ue / comassignment runs
# ---------------------------------------------------------------------------
def fake_assignment_factory():
    seen = {}

    def fake_assignment(itr, choiceset, user, routelocation, weights,
                        meanstd28, meanstd2, member, fix_user, realtime_user,
                        a0, inputagent, bigloop, dsize, num_tdlink_rows):
        seen.setdefault("groups", []).append(
            (set(int(x) for x in member), set(int(x) for x in fix_user),
             set(int(x) for x in realtime_user)))
        choice = np.zeros(dsize, dtype=int)
        rpos = np.zeros(dsize, dtype=int)
        for j in range(dsize):
            aid = int(inputagent[j][0])
            if aid < 60000000:
                choice[j] = 0 if OD[aid] == (1, 2) else 1
                rpos[j] = 1
        return choice, rpos, choice.copy(), rpos.copy(), 0.0

    return fake_assignment, seen


def fake_comassignment_factory():
    def fake_comassignment(itr, choiceset, user, routelocation, weights,
                           meanstd28, meanstd2, member, fix_user,
                           realtime_user, a0, inputagent, bigloop, dsize,
                           num_tdlink_rows, engine=None):
        # Every row, background included, is returned as a phase row with
        # a route-0 choice for its own OD -- the real comassignment does
        # this for EE agents departing in-window, so the actual-phase loop
        # must skip background rows itself.
        com_rows = list(range(dsize))
        com_choice = np.zeros(dsize, dtype=int)
        com_rpos = np.zeros(dsize, dtype=int)
        for j in range(dsize):
            if (int(float(inputagent[j][2])), int(float(inputagent[j][3]))) == (2, 1):
                com_choice[j] = 1
        return (com_choice, com_rpos, {}, 0.0, None,
                np.zeros(dsize, dtype=int), com_rows)

    return fake_comassignment


def stub_run_pysim(data_dir, timeout, label, stdout=None, **kw):
    # **kw because the real run_pysim grew an iteration= keyword for the
    # resource profiler, and msa.py, msa_ue.py and scenarios_ue.py all
    # pass it. A stub that mirrors today's signature exactly breaks on
    # the next keyword, and it broke quietly: main() caught the
    # TypeError, printed the traceback into the log, and still exited 0
    # with 19 checks instead of 52. The stub doesn't care about any of
    # these arguments, so it shouldn't have an opinion about them.
    write_engine_outputs(data_dir)


def read_input_agent(data_dir):
    with open(os.path.join(data_dir, "input_agent.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(float(r["agent_id"])): r["path_node_sequence"] for r in rows}


# ---------------------------------------------------------------------------
# 3. msa() end-to-end with mocks
# ---------------------------------------------------------------------------
def test_msa(root):
    os.environ["DTALITE_MSA_MAX_ITR"] = "1"
    data_dir = make_data_dir(os.path.join(root, "msa"))
    os.chdir(os.path.join(root, "msa"))
    fake_assignment, seen = fake_assignment_factory()
    msa_mod.assignment = fake_assignment
    msa_mod.comassignment = fake_comassignment_factory()
    msa_mod._load_xlsx_weights = lambda: (
        np.zeros((5, 6)), np.zeros((5, 6)),
        np.zeros((3, 5)), np.zeros((3, 5)))
    engine_mod.run_pysim = stub_run_pysim
    msa_mod.msa(bigloop=1, p=0.5, p_fix=0.3, p_realtime=0.2, seed=1,
                network="baltimore", engine="pysim")
    paths = read_input_agent(data_dir)
    bg_ok = all(paths[aid] == TEMPLATE_PATH[aid]
                for aid in EE_IDS + WU_IDS)
    check("msa: background paths byte-identical to template", bg_ok,
          {aid: paths[aid] for aid in EE_IDS + WU_IDS})
    int_ok = all(paths[aid] == ROUTE[OD[aid]][0] for aid in INTERNAL_IDS)
    check("msa: internal paths follow mocked actual choice (route 0)",
          int_ok)
    groups_ok = all(
        not (g[0] | g[1] | g[2]) & set(range(20, 25))
        for g in seen["groups"])
    check("msa: dividerand groups hold no background rows", groups_ok,
          seen["groups"])
    check("msa: UOinfor outputs written",
          os.path.isfile(os.path.join(data_dir, "1UOinfor_agent.csv")))


# ---------------------------------------------------------------------------
# 4. msa_ue() end-to-end with mocks
# ---------------------------------------------------------------------------
def test_msa_ue(root):
    os.environ["DTALITE_MSA_MAX_ITR"] = "1"
    d = os.path.join(root, "msa_ue")
    data_dir = make_data_dir(d)
    os.chdir(d)
    ue_path = os.path.join(d, "ue_routes.csv")
    with open(ue_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["agent_id", "path_node_sequence"])
        for aid in INTERNAL_IDS:
            w.writerow([aid, ROUTE[OD[aid]][1]])
    fake_assignment, seen = fake_assignment_factory()
    msa_ue_mod.assignment = fake_assignment
    msa_ue_mod.comassignment = fake_comassignment_factory()
    engine_mod.run_pysim = stub_run_pysim
    msa_ue_mod.msa_ue(bigloop=1, p=0.5, p_fix=0.3, p_realtime=0.2,
                      ue_routes_path=ue_path, seed=1, network="baltimore",
                      engine="pysim")
    paths = read_input_agent(data_dir)
    bg_ok = all(paths[aid] == TEMPLATE_PATH[aid]
                for aid in EE_IDS + WU_IDS)
    check("msa_ue: background paths byte-identical to template", bg_ok,
          {aid: paths[aid] for aid in EE_IDS + WU_IDS})
    int_ok = all(paths[aid] == ROUTE[OD[aid]][0] for aid in INTERNAL_IDS)
    check("msa_ue: internal paths follow mocked actual choice (route 0)",
          int_ok)
    groups_ok = all(
        not (g[0] | g[1] | g[2]) & set(range(20, 25))
        for g in seen["groups"])
    check("msa_ue: dividerand groups hold no background rows", groups_ok)


# ---------------------------------------------------------------------------
# 5. comassignment() end-to-end (real code, stubbed engine only)
# ---------------------------------------------------------------------------
def test_comassignment(root):
    d = os.path.join(root, "comassign")
    data_dir = make_data_dir(d)
    os.chdir(d)
    choiceset = np.empty((2, 2), dtype=object)
    choiceset[0, 0], choiceset[0, 1] = "1;5;2;", "1;6;2;"
    choiceset[1, 0], choiceset[1, 1] = "2;5;1;", "2;6;1;"
    routelocation = np.array([[1, 2, 1, 0, 0], [1, 2, 1, 1, 0],
                              [2, 1, 1, 0, 1], [2, 1, 1, 1, 1]], dtype=float)
    user = np.array([[aid, 1] for aid in [a[0] for a in AGENTS]], dtype=int)
    weights = np.zeros((2, 6))
    weights[0, :5] = [0.1, 0.2, 0.3, 0.4, 0.5]
    meanstd28 = np.array([[-2.73, -2.68, 2.05, -0.31, 6.0],
                          [1.59, 3.72, 3.07, 0.37, 6.46]])
    meanstd2 = np.array([[0.0, 0.0, 0.0, 0.0, 0.0],
                         [1.0, 1.0, 1.0, 0.0, 1.0]])
    member, rt, fix = msa_mod.dividerand(np.arange(20), 0.5, 0.2, 0.3, seed=1)
    a0 = np.array([[DEPARTURE[aid], OD[aid][0], OD[aid][1]]
                   for aid in [a[0] for a in AGENTS]], dtype=float)
    inputagent = [list(row) for row in agent_rows()]
    engine_mod.run_pysim = stub_run_pysim
    out = assignment_mod.comassignment(
        100, choiceset, user, routelocation, weights, meanstd28, meanstd2,
        member, fix, rt, a0, inputagent, 1, 25, None, engine="pysim")
    com_rows = out[6]
    ee3_row = 22  # agent 60000003, departure 1080 -> phase 6
    check("comassignment: EE agent (dep 1080) is a phase row",
          ee3_row in [int(r) for r in com_rows], com_rows)
    check("comassignment: EE agent keeps template path in inputagent",
          inputagent[ee3_row][11] == TEMPLATE_PATH[60000003],
          inputagent[ee3_row][11])
    bg_ok = all(inputagent[20 + k][11] == TEMPLATE_PATH[aid]
                for k, aid in enumerate(EE_IDS + WU_IDS))
    check("comassignment: all background rows keep template paths", bg_ok)
    phase_paths = read_input_agent(data_dir)
    check("comassignment: phase input_agent.csv keeps EE template path",
          phase_paths.get(60000003) == TEMPLATE_PATH[60000003],
          phase_paths.get(60000003))


# ---------------------------------------------------------------------------
# 6. preference_reaction.main() end-to-end (stubbed engine only)
# ---------------------------------------------------------------------------
def test_reaction(root):
    d = os.path.join(root, "reaction")
    data_dir = make_data_dir(d)
    staging = os.path.join(d, "staging")
    os.makedirs(staging, exist_ok=True)
    guidance = os.path.join(staging, "ue_routes.csv")
    with open(guidance, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["agent_id", "path_node_sequence"])
        for aid in INTERNAL_IDS:
            w.writerow([aid, ROUTE[OD[aid]][1]])
        for aid in EE_IDS + WU_IDS:
            w.writerow([aid, TEMPLATE_PATH[aid]])
    result_dir = os.path.join(d, "results")
    os.chdir(d)

    def fake_run_dtalite(dd, exe, timeout, engine=None):
        write_output_agent_30col(
            os.path.join(dd, "output_agent.csv"),
            {"int": 10.0, "ee": 20.0, "wu": 30.0})

    pr_mod.run_dtalite = fake_run_dtalite
    pr_mod.main(["--guidance-csv", guidance, "--data-dir", data_dir,
                 "--result-dir", result_dir, "--test-name", "Test 4 (UE)",
                 "--network", "baltimore", "--engine", "pysim"])
    with open(os.path.join(result_dir, "reaction_summary.txt")) as f:
        summary = f.read()
    check("reaction: no crash on 960-1019 departures (main returned)", True)
    check("reaction: satisfaction counts internal only (0 / 20)",
          "satisfaction: 0 / 20 = 0.00%" in summary)
    check("reaction: vehicle-hours internal only (3.33)",
          "vehicle-hours (actual run): 3.33" in summary)
    check("reaction: background completions reported",
          "background completed   : 2 warmup + 3 EE" in summary)
    with open(os.path.join(result_dir, "actual_routes.csv"),
              newline="") as f:
        rows = {int(float(r["agent_id"])): r for r in csv.DictReader(f)}
    bg_ok = all(rows[aid]["actual_route"] == TEMPLATE_PATH[aid].rstrip(";")
                + ";" for aid in EE_IDS + WU_IDS)
    check("reaction: background actual paths equal template paths", bg_ok)
    check("reaction: background rows not counted satisfied",
          all(rows[aid]["satisfied"] == "" for aid in EE_IDS + WU_IDS))
    with open(os.path.join(data_dir, "input_agent.csv"), newline="") as f:
        in_rows = {int(float(r["agent_id"])): r["path_node_sequence"]
                   for r in csv.DictReader(f)}
    check("reaction: input_agent.csv keeps background template paths",
          all(in_rows[aid] == TEMPLATE_PATH[aid]
              for aid in EE_IDS + WU_IDS))


# ---------------------------------------------------------------------------
# 7. scenarios_realtime.assign_paths
# ---------------------------------------------------------------------------
def test_assign_paths():
    agents = pd.DataFrame({
        "_agent_id": [a[0] for a in AGENTS],
        "_od": [OD[a[0]] for a in AGENTS],
        "_departure": [DEPARTURE[a[0]] for a in AGENTS],
        "interval_m": [DEPARTURE[a[0]] for a in AGENTS],
    })
    od_routes = {}
    for od in [(1, 2), (2, 1)]:
        od_routes[od] = [((1, 5, 2), [(1, 5), (5, 2)]),
                         ((1, 6, 2), [(1, 6), (6, 2)])] \
            if od == (1, 2) else \
            [((2, 5, 1), [(2, 5), (5, 1)]),
             ((2, 6, 1), [(2, 6), (6, 1)])]
    free_flow = {(a, b): 1.0 for a, b in LINKS}
    paths, stats = rt_mod.assign_paths(agents, od_routes, free_flow, {}, 1)
    bg_ok = all(paths[aid][0] is None for aid in EE_IDS + WU_IDS)
    check("assign_paths: background keeps template path (None)", bg_ok)
    check("assign_paths: n_background == 5, n_missing_od == 0",
          stats["n_background"] == 5 and stats["n_missing_od"] == 0, stats)
    check("assign_paths: internal agents get routes",
          all(paths[aid][0] is not None for aid in INTERNAL_IDS))


# ---------------------------------------------------------------------------
# 8. scenario vehicle-hours
# ---------------------------------------------------------------------------
def test_scenario_vh(root):
    d = os.path.join(root, "vh")
    data_dir = make_data_dir(d)
    vh, note = ue_mod.vehicle_hours(
        __import__("pathlib").Path(data_dir), {"output_agent.csv"},
        lambda msg: None)
    check("scenarios_ue.vehicle_hours: internal only (3.33)",
          vh is not None and abs(vh - 200.0 / 60.0) < 1e-9,
          (vh, note))
    check("scenarios_ue.vehicle_hours: note names frozen background",
          "2 warmup + 3 EE frozen" in note, note)
    vh2, n2, wu2, ee2 = rt_mod.read_vehicle_hours(
        os.path.join(data_dir, "output_agent.csv"))
    check("scenarios_realtime.read_vehicle_hours: (3.33, 20, 2, 3)",
          abs(vh2 - 200.0 / 60.0) < 1e-9 and (n2, wu2, ee2) == (20, 2, 3),
          (vh2, n2, wu2, ee2))


# ---------------------------------------------------------------------------
# 9. wholerunner stats
# ---------------------------------------------------------------------------
def test_wholerunner_stats(root):
    d = os.path.join(root, "wr")
    os.makedirs(d, exist_ok=True)

    def write_pair(prefix):
        for tag, route_idx in (("UOinfor", 0), ("actual", 1)):
            with open(os.path.join(d, "%s%s_agent.csv" % (prefix, tag)),
                      "w", newline="") as f:
                w = csv.writer(f, lineterminator="\r\n")
                w.writerow(["agent_id", "travel_time_in_min",
                            "path_node_sequence"])
                for aid in INTERNAL_IDS:
                    w.writerow([aid, 10.0, ROUTE[OD[aid]][route_idx]])
                for aid in EE_IDS + WU_IDS:
                    tt = 20.0 if aid < 70000000 else 30.0
                    w.writerow([aid, tt, TEMPLATE_PATH[aid]])

    write_pair("1")
    sat, veh = wr_mod.proposed_metrics(os.path.join(d, "1UOinfor_agent.csv"),
                                       os.path.join(d, "1actual_agent.csv"))
    check("wholerunner.proposed_metrics: satisfaction 0%% internal only",
          sat == 0.0, sat)
    check("wholerunner.proposed_metrics: vehicle-hours 3.33 internal only",
          abs(veh - 200.0 / 60.0) < 1e-9, veh)
    summary_path = os.path.join(d, "proposed_summary.txt")
    wr_mod.generate_proposed_summary(1, d, summary_path, network="baltimore")
    with open(summary_path) as f:
        text = f.read()
    check("wholerunner summary: agents (internal): 20",
          "agents (internal): 20" in text)
    check("wholerunner summary: background completed line",
          "background completed: 2 warmup + 3 EE" in text)


# ---------------------------------------------------------------------------
# 10. mpr_aggregate
# ---------------------------------------------------------------------------
def test_mpr(root):
    d = os.path.join(root, "mpr")
    os.makedirs(d, exist_ok=True)
    for tag, route_idx in (("UOinfor", 0), ("actual", 1)):
        with open(os.path.join(d, "1%s_agent.csv" % tag),
                  "w", newline="") as f:
            w = csv.writer(f, lineterminator="\r\n")
            w.writerow(["agent_id", "travel_time_in_min",
                        "path_node_sequence"])
            for aid in INTERNAL_IDS:
                w.writerow([aid, 10.0, ROUTE[OD[aid]][route_idx]])
            for aid in EE_IDS + WU_IDS:
                tt = 20.0 if aid < 70000000 else 30.0
                w.writerow([aid, tt, TEMPLATE_PATH[aid]])
    r = mpr_mod.analyze_bigloop(d, 1, seed=42)
    check("mpr_aggregate: n_agents is internal (20)",
          r["n_agents"] == 20, r["n_agents"])
    check("mpr_aggregate: background counts (3 EE, 2 warmup)",
          (r["n_ee"], r["n_wu"]) == (3, 2), (r["n_ee"], r["n_wu"]))
    member, rt, _fix = msa_mod.dividerand(np.arange(20), 0.1, 0.36, 0.54,
                                          seed=42)
    guided = set(int(x) for x in list(member) + list(rt))
    check("mpr_aggregate: guided set matches msa.dividerand (9 agents)",
          r["n_common"] == 9 and r["n_guided"] == 9,
          (r["n_common"], len(guided)))
    check("mpr_aggregate: satisfaction over guided internal only (0 sat)",
          r["n_sat"] == 0 and r["n_common"] == 9, r)
    check("mpr_aggregate: vehicle-hours internal only (3.33)",
          abs(r["veh_hrs"] - 200.0 / 60.0) < 1e-9, r["veh_hrs"])


def main():
    log_path = os.path.join(HERE, "test_frozen_background.log")
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    root = tempfile.mkdtemp(prefix="frozen_bg_test_")
    start_cwd = os.getcwd()
    try:
        test_helpers()
        test_dividerand()
        test_msa(root)
        test_msa_ue(root)
        test_comassignment(root)
        test_reaction(root)
        test_assign_paths()
        test_scenario_vh(root)
        test_wholerunner_stats(root)
        test_mpr(root)
    except Exception:
        import traceback
        traceback.print_exc()
        # An exception is a failure, not a shorter test. Without this
        # the run exits 0 having silently skipped every check after the
        # one that blew up, which is how a broken engine stub passed.
        check("test suite ran to completion", False,
              "exception above; later checks did not run")
    finally:
        os.chdir(start_cwd)
        sys.stdout = old_stdout
    out = buf.getvalue()
    n_fail = sum(1 for _n, ok in RESULTS if not ok)
    out += "\n%d checks, %d failed\n" % (len(RESULTS), n_fail)
    with open(log_path, "w", newline="") as f:
        f.write(out.replace("\n", "\r\n"))
    print(out, end="")
    print("log: %s" % log_path)
    print("temp dir (kept for inspection): %s" % root)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

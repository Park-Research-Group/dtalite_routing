"""Fit Baltimore EE (through) traffic corridor by corridor from GEH results.

The idea is simple. For each highway corridor that passes through the
network, look at the count stations along it, work out how many cars
per hour the corridor is short, and send that many through cars along
it. A station deficit is a flow, not a pile of cars, so the corridor
deficit is the average station deficit along the corridor -- summing
stations would count the same car at every station it passes.

One optimization ties the corridors together, because real through
cars also go from one highway to another (I-95 to I-70, Bay Bridge to
I-695, and so on). The variables are flows on individual EE routes.
Each route contributes to a corridor in proportion to the fraction of
that corridor's stations it actually crosses, so a car that uses half
of I-695 only gets half credit for I-695. A mild prior keeps the
solution from doing anything silly: big crossings are preferred over
small ones, and same-highway movements (I-95 south to I-95 north) are
preferred over odd ones. There are no hard caps.

Generation samples a zone pair by share and then draws a path
uniformly from that pair's route list, so route flows are written back
as route copies in the choice sets (a route carrying 30% of its pair
gets about 30% of the copies). Both output files therefore have to be
installed together.

Observed counts: AADT is two-way, but divided-highway stations snap
to one directed link, so the directional target is obs17 / 2.
Simulated counts are scaled from --sim-agents to --target-agents.

Examples:
  python fit_ee_corridors.py
  python fit_ee_corridors.py --stations baltimore_data/geh_700k_stations.csv ^
      --sim-agents 700000 --target-agents 600000 --out-dir ee_fit_v2

Needs numpy, pandas, and scipy, all of which the runner already uses.
"""

import argparse
import collections
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

# Corridors that pass through the network and that EE routes can use.
# I-795 is a spur, but it's kept as a target so the fit doesn't flood
# it while trying to fill I-695. Spurs and local freeways that EE
# can't legitimately fill (MD-100, MD-32, US-29, I-195, I-395, MD-10,
# MD-702) are reported after the fit but not targeted.
TARGET_CORRIDORS = ["I-95", "I-695", "I-83", "I-70", "US-50/I-595",
                    "I-97", "MD-295", "I-895", "I-795"]
REPORT_CORRIDORS = ["MD-100", "MD-32", "US-29", "I-195", "I-395",
                    "MD-10", "MD-702"]
CORRIDOR_ALIASES = {"MD-695": "I-695", "I-595": "US-50/I-595",
                    "US-50": "US-50/I-595"}

# Approximate directional volumes at each crossing zone, from the
# boundary stations in the GEH file. These only shape the prior; they
# are not caps. Zone 327 covers both I-95 NE crossings.
CROSSING_SCALE = {165: 6500, 213: 4000, 197: 2500, 220: 1600,
                  225: 700, 264: 600, 268: 2400, 327: 5500}
# Same-highway through movements get a prior bonus.
SAME_HIGHWAY = {(165, 327), (327, 165), (213, 327), (327, 213),
                (197, 213), (213, 197)}


def parse_args():
    p = argparse.ArgumentParser(
        description="Fit EE through traffic to highway corridor deficits "
                    "from a GEH stations CSV.")
    p.add_argument("--stations", default="baltimore_data/geh_700k_stations.csv",
                   help="GEH stations CSV (default: %(default)s)")
    p.add_argument("--choice-sets",
                   default="baltimore_files/choice_sets/ee_choice_sets.pkl",
                   help="EE choice sets pickle (default: %(default)s)")
    p.add_argument("--crossings",
                   default="baltimore_files/audit/ee_crossings_entry_exit.csv",
                   help="EE crossings audit CSV (default: %(default)s)")
    p.add_argument("--distribution",
                   default="baltimore_files/demand/ee_od_distribution.csv",
                   help="current EE distribution, read only as a format "
                        "check (default: %(default)s)")
    p.add_argument("--sim-agents", type=int, default=700000,
                   help="internal agents in the GEH run (default: %(default)s)")
    p.add_argument("--target-agents", type=int, default=600000,
                   help="internal agents EE is being sized for "
                        "(default: %(default)s)")
    p.add_argument("--keep", default="N1,NE1,NE2,NE3,NW1,SE1,SW1,SW3,W2",
                   help="comma-separated crossings to keep "
                        "(default: %(default)s)")
    p.add_argument("--corridors", default=",".join(TARGET_CORRIDORS),
                   help="comma-separated corridors to fill")
    p.add_argument("--regularization", type=float, default=0.00003,
                   help="prior strength; larger means less EE and "
                        "corridors left short (default: %(default)s)")
    p.add_argument("--copies-per-pair", type=int, default=50,
                   help="route copies used to encode route weights "
                        "within each zone pair (default: %(default)s)")
    p.add_argument("--out-dir", default="ee_fit_out",
                   help="output directory (default: %(default)s)")
    return p.parse_args()


def load_stations(path, sim_agents, target_agents):
    d = pd.read_csv(path)
    h = d[(d.snap_link_type == "motorway") & (d.one_way == 1)
          & (d.ramp == 0)].copy()
    h["corr"] = h.corridor.replace(CORRIDOR_ALIASES)
    h = h[h["corr"].isin(TARGET_CORRIDORS + REPORT_CORRIDORS)]
    h = h.reset_index(drop=True)
    h["obs"] = h.obs17 / 2                       # directional
    h["sim"] = h.sim_h17 * target_agents / sim_agents
    h["deficit"] = h.obs - h.sim
    # Broken snaps: a major highway station with almost no simulated
    # traffic snapped to the wrong link (the I-95 tunnel station has
    # 23 vehicles), and tiny-observed stations are welcome centers
    # and the like. Neither says anything about through traffic.
    h["good"] = (h.obs >= 500) & ~(h.sim < 0.05 * h.obs)
    return h


def load_routes(choice_sets, crossings, keep):
    cr = pd.read_csv(crossings)
    entry = {int(r.entry_node): r.crossing for r in cr.itertuples()
             if r.crossing in keep}
    exit_nodes = {int(r.exit_node) for r in cr.itertuples()
                  if r.crossing in keep}
    with open(choice_sets, "rb") as f:
        cs = pickle.load(f)
    routes = []
    for pair in sorted(cs):
        for route in cs[pair]:
            if route[0] in entry and route[-1] in exit_nodes:
                routes.append((pair, route))
    return routes, entry


def incidence(h, routes):
    """Station x route matrix: 1 where the route crosses the station link."""
    by_link = collections.defaultdict(list)
    for i, r in h.iterrows():
        if r.good:
            by_link[(int(r.link_from), int(r.link_to))].append(i)
    A = np.zeros((len(h), len(routes)))
    for j, (_, route) in enumerate(routes):
        for link in set(zip(route, route[1:])):
            for i in by_link.get(link, []):
                A[i, j] = 1
    return A


def corridor_rows(h, A, corridors):
    """Average station deficit per corridor, and each route's credit."""
    C, y, obs, sim, info = [], [], [], [], []
    for c in corridors:
        idx = np.where((h["corr"] == c) & h.good)[0]
        all_idx = np.where(h["corr"] == c)[0]
        C.append(A[idx].mean(0) if len(idx) else np.zeros(A.shape[1]))
        y.append(h.deficit.iloc[idx].mean())
        obs.append(h.obs.iloc[idx].mean())
        sim.append(h.sim.iloc[idx].mean())
        info.append((c, len(all_idx), len(idx),
                     h.deficit.iloc[idx].median(),
                     h.deficit.iloc[idx].quantile(0.25),
                     h.deficit.iloc[idx].quantile(0.75),
                     int((A[idx].sum(1) > 0).sum())))
    return np.array(C), np.array(y), np.array(obs), np.array(sim), info


def fit(C, y, obs, routes, lam):
    scale = np.array([np.sqrt(CROSSING_SCALE.get(k[0], 1000)
                              * CROSSING_SCALE.get(k[1], 1000))
                      * (2 if k in SAME_HIGHWAY else 1)
                      for k, _ in routes], float)
    W = 1 / obs      # fit relative corridor errors, not raw vehicles
    M = np.vstack([C * W[:, None], np.sqrt(lam) * np.diag(10 / scale)])
    t = np.concatenate([y * W, np.zeros(len(routes))])
    return lsq_linear(M, t, bounds=(0, np.inf)).x


def encode(routes, x, copies_per_pair):
    """Turn route flows into zone-pair shares plus route copies.

    Returns the choice sets to write and the effective route flows
    after rounding to whole copies, so the reported fit is the fit
    that will actually run.
    """
    by_pair = collections.defaultdict(list)
    for j, (pair, route) in enumerate(routes):
        if x[j] > 1:
            by_pair[pair].append((j, route, x[j]))
    choice_sets, effective = {}, np.zeros(len(routes))
    for pair, items in by_pair.items():
        total = sum(v for _, _, v in items)
        raw = np.array([v / total * copies_per_pair for _, _, v in items])
        copies = np.floor(raw).astype(int)
        # Largest remainders get the leftover copies.
        for i in np.argsort(-(raw - copies))[:copies_per_pair - copies.sum()]:
            copies[i] += 1
        lst = []
        for (j, route, _), n in zip(items, copies):
            lst += [route] * n
            effective[j] = total * n / copies_per_pair
        choice_sets[pair] = lst
    return choice_sets, effective


def main():
    args = parse_args()
    keep = {s.strip() for s in args.keep.split(",") if s.strip()}
    corridors = [s.strip() for s in args.corridors.split(",") if s.strip()]
    if Path(args.distribution).exists():
        pd.read_csv(args.distribution)   # format check only

    h = load_stations(args.stations, args.sim_agents, args.target_agents)
    routes, entry_node = load_routes(args.choice_sets, args.crossings, keep)
    A = incidence(h, routes)
    C, y, obs, sim, info = corridor_rows(h, A, corridors)
    x = fit(C, y, obs, routes, args.regularization)
    choice_sets, x = encode(routes, x, args.copies_per_pair)
    total = x.sum()

    print(f"EE corridor fit: {len(routes)} routes at {len(keep)} crossings, "
          f"sim scaled {args.sim_agents:,} -> {args.target_agents:,}")
    print(f"Broken snaps excluded: {int((~h.good).sum())} of {len(h)} "
          f"corridor stations\n")
    head = (f"{'corridor':<12}{'stns':>5}{'good':>5}{'cov':>4}"
            f"{'obs/h':>7}{'sim/h':>7}{'short':>7}{'med':>7}"
            f"{'IQR':>13}{'before':>7}{'after':>7}")
    print(head)
    rows = []
    after = sim + C @ x
    for (c, n, ng, med, q1, q3, cov), o, s, a, d in zip(info, obs, sim, after, y):
        print(f"{c:<12}{n:>5}{ng:>5}{cov:>4}{o:>7.0f}{s:>7.0f}{d:>7.0f}"
              f"{med:>7.0f}{f'{q1:.0f}-{q3:.0f}':>13}{s/o:>7.2f}{a/o:>7.2f}")
        rows.append([c, n, ng, cov, o, s, d, med, q1, q3, s / o, a / o, "target"])

    print("\nNot targeted (spurs and local freeways EE can't fill):")
    C2, y2, obs2, sim2, info2 = corridor_rows(h, A, REPORT_CORRIDORS)
    for (c, n, ng, med, q1, q3, cov), o, s, a, d in zip(
            info2, obs2, sim2, sim2 + C2 @ x, y2):
        print(f"{c:<12}{n:>5}{ng:>5}{cov:>4}{o:>7.0f}{s:>7.0f}{d:>7.0f}"
              f"{med:>7.0f}{f'{q1:.0f}-{q3:.0f}':>13}{s/o:>7.2f}{a/o:>7.2f}")
        rows.append([c, n, ng, cov, o, s, d, med, q1, q3, s / o, a / o, "report"])

    od = collections.Counter()
    entry = collections.Counter()
    for (pair, route), v in zip(routes, x):
        od[pair] += v
        entry[(entry_node[route[0]], pair[0])] += v
    print(f"\nEE total: {total:,.0f} agents/hour. The code draws EE "
          f"uniformly over 900-1080 (3 hours), so use "
          f"--ee-agents {round(3 * total)}")
    print("\nEntry volumes per hour (boundary scale is the observed "
          "directional volume, all traffic):")
    for (name, zone), v in sorted(entry.items()):
        if v > 1:
            print(f"  {name:<4} zone {zone}: {v:7.0f}   "
                  f"(zone boundary scale ~{CROSSING_SCALE.get(zone, 0):,})")
    print("\nBiggest OD flows per hour:")
    for pair, v in od.most_common(12):
        if v > 1:
            print(f"  {pair[0]} -> {pair[1]}: {v:7.0f}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dist = [(a, b, choice_sets[(a, b)][0][0], choice_sets[(a, b)][0][-1],
             od[(a, b)] / total) for a, b in sorted(choice_sets)]
    pd.DataFrame(dist, columns=["from_zone_id", "to_zone_id", "from_node_id",
                                "to_node_id", "share"]).to_csv(
        out / "ee_od_distribution.csv", index=False, lineterminator="\r\n")
    with open(out / "ee_choice_sets.pkl", "wb") as f:
        pickle.dump(choice_sets, f)
    pd.DataFrame(rows, columns=["corridor", "stations", "good", "covered",
                                "obs_per_hour", "sim_per_hour", "short",
                                "median_short", "q1", "q3", "ratio_before",
                                "ratio_after", "kind"]).to_csv(
        out / "corridor_summary.csv", index=False, lineterminator="\r\n")
    print(f"\nWrote {out}/ee_od_distribution.csv, ee_choice_sets.pkl "
          f"({len(choice_sets)} zone pairs), corridor_summary.csv")
    print("Back up the originals before installing both EE files together.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Difference two LinkMOE files (no-EE vs +EE) and show the distribution
of per-link volume changes, absolute and percentage, so we can pick an
EE-link cutoff from the shape of the data instead of guessing.

Optionally cross-checks against true EE volumes extracted from the +EE
run's output_agent.csv: EE agents (ID >= 60,000,000) are frozen on
their sampled paths, so counting EE path traversals per link gives the
exact EE vehicles on each link. For each candidate delta cutoff the
script then reports how many true EE links it captures and how many
flagged links carry no EE at all.

Usage:
  python ee_link_diff.py --noee results_cal_400k\\test1\\ue\\predicted_LinkMOE.csv ^
      --ee results_cal_400k_ee10k\\test1\\ue\\predicted_LinkMOE.csv ^
      --ee-agents results_cal_400k_ee10k\\test1\\ue\\full_results\\output_agent.csv ^
      --out ee_diff_400k
"""

import argparse
import csv
import math
import sys
from collections import defaultdict

EE_ID_MIN = 60000000


def parse_float(text):
    try:
        val = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def parse_int(text):
    val = parse_float(text)
    return int(val) if val is not None else None


def load_linkmoe(path):
    """Return ({(u, v): total_link_volume}, {hour: network total}).

    Same parsing rules as geh_calibration.py: header row starts with
    from_node_id, columns matched by name, repeated header rows and
    ragged rows tolerated."""
    volumes = {}
    hour_totals = defaultdict(float)
    col = {}
    header_seen = False
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if not header_seen:
                if row and row[0].strip() == "from_node_id":
                    header = [c.strip() for c in row]
                    for name in ("from_node_id", "to_node_id",
                                 "total_link_volume"):
                        if name in header:
                            col[name] = header.index(name)
                    for h in range(1, 25):
                        name = "vol_h%d" % h
                        if name in header:
                            col[name] = header.index(name)
                    header_seen = True
                continue
            if not row or row[0].strip() == "from_node_id":
                continue
            if "from_node_id" not in col or "to_node_id" not in col:
                continue
            if len(row) <= max(col["from_node_id"], col["to_node_id"]):
                continue
            u = parse_int(row[col["from_node_id"]])
            v = parse_int(row[col["to_node_id"]])
            if u is None or v is None:
                continue
            total = None
            if "total_link_volume" in col and len(row) > col["total_link_volume"]:
                total = parse_float(row[col["total_link_volume"]])
            hours_sum = 0.0
            for h in range(1, 25):
                name = "vol_h%d" % h
                if name in col and len(row) > col[name]:
                    val = parse_float(row[col[name]])
                    if val is not None:
                        hour_totals[h] += val
                        hours_sum += val
            if total is None:
                total = hours_sum
            volumes[(u, v)] = total
    if not volumes:
        raise ValueError("no link rows read from %s" % path)
    return volumes, dict(hour_totals)


def load_ee_link_counts(path):
    """Return ({(u, v): EE vehicles}, n_ee_agents) from output_agent.csv."""
    counts = defaultdict(int)
    n_ee = 0
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = None
        i_id = i_path = None
        for row in reader:
            if header is None:
                names = [c.strip() for c in row]
                if "agent_id" in names and "path_node_sequence" in names:
                    header = names
                    i_id = names.index("agent_id")
                    i_path = names.index("path_node_sequence")
                continue
            if len(row) <= max(i_id, i_path):
                continue
            agent_id = parse_int(row[i_id])
            if agent_id is None or agent_id < EE_ID_MIN:
                continue
            try:
                nodes = [int(float(p.strip()))
                         for p in row[i_path].split(";") if p.strip()]
            except ValueError:
                continue
            if len(nodes) < 2:
                continue
            n_ee += 1
            for a, b in zip(nodes, nodes[1:]):
                counts[(a, b)] += 1
    if n_ee == 0:
        raise ValueError("no EE agents (ID >= %d) found in %s"
                         % (EE_ID_MIN, path))
    return dict(counts), n_ee


def percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


def print_bins(values, edges, label):
    print(label)
    counts = [0] * (len(edges) + 1)
    for val in values:
        placed = False
        for i, edge in enumerate(edges):
            if val <= edge:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    lo = "-inf"
    for i, edge in enumerate(edges):
        print("  (%s, %s] : %d" % (lo, edge, counts[i]))
        lo = edge
    print("  (%s, inf) : %d" % (lo, counts[-1]))


def save_plots(deltas_pos, pcts, out_prefix):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping PNG plots "
              "(text histograms above carry the same information)")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    ax.hist(deltas_pos, bins=bins, edgecolor="black", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("delta volume, vehicles (EE run minus no-EE run), delta > 0 only")
    ax.set_ylabel("links (log scale)")
    ax.set_title("Per-link absolute volume change distribution")
    fig.tight_layout()
    fig.savefig(out_prefix + "_delta_abs.png", dpi=150)
    plt.close(fig)

    clipped = [max(-100.0, min(500.0, p)) for p in pcts]
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = [-100, -50, -25, -10, -5, -1, 0, 1, 5, 10, 25, 50, 100,
            200, 500]
    ax.hist(clipped, bins=bins, edgecolor="black", linewidth=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("percentage volume change (clipped to [-100, 500])")
    ax.set_ylabel("links (log scale)")
    ax.set_title("Per-link percentage volume change distribution")
    fig.tight_layout()
    fig.savefig(out_prefix + "_delta_pct.png", dpi=150)
    plt.close(fig)
    print("wrote %s_delta_abs.png and %s_delta_pct.png"
          % (out_prefix, out_prefix))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noee", required=True,
                        help="predicted_LinkMOE.csv from the no-EE run")
    parser.add_argument("--ee", required=True,
                        help="predicted_LinkMOE.csv from the +EE run")
    parser.add_argument("--ee-agents", default=None,
                        help="output_agent.csv from the +EE run "
                             "(optional ground-truth cross-check)")
    parser.add_argument("--out", default="ee_diff",
                        help="output prefix (default ee_diff)")
    args = parser.parse_args(argv)

    vol_noee, hours_noee = load_linkmoe(args.noee)
    vol_ee, hours_ee = load_linkmoe(args.ee)
    print("links: no-EE %d, +EE %d" % (len(vol_noee), len(vol_ee)))
    for label, hours in (("no-EE", hours_noee), ("+EE", hours_ee)):
        populated = {h: round(t) for h, t in sorted(hours.items()) if t > 0}
        print("%s network volume by vol_h column: %s" % (label, populated))

    links = sorted(set(vol_noee) | set(vol_ee))
    rows = []
    for link in links:
        base = vol_noee.get(link, 0.0)
        with_ee = vol_ee.get(link, 0.0)
        delta = with_ee - base
        pct = 100.0 * delta / base if base > 0 else None
        rows.append((link, base, with_ee, delta, pct))

    deltas = [r[3] for r in rows]
    deltas_pos = sorted(d for d in deltas if d > 0)
    pcts = [r[4] for r in rows if r[4] is not None]
    pcts_sorted = sorted(pcts)
    print("\ndelta = +EE volume minus no-EE volume, per link")
    print("  links total %d | delta > 0: %d | delta = 0: %d | delta < 0: %d"
          % (len(rows), len(deltas_pos),
             sum(1 for d in deltas if d == 0),
             sum(1 for d in deltas if d < 0)))
    print("  sum of positive deltas: %.0f vehicles; "
          "sum of negative deltas: %.0f"
          % (sum(deltas_pos), sum(d for d in deltas if d < 0)))
    if deltas_pos:
        print("  positive-delta percentiles: p50 %.1f, p75 %.1f, "
              "p90 %.1f, p95 %.1f, p99 %.1f, max %.1f"
              % (percentile(deltas_pos, 0.50), percentile(deltas_pos, 0.75),
                 percentile(deltas_pos, 0.90), percentile(deltas_pos, 0.95),
                 percentile(deltas_pos, 0.99), deltas_pos[-1]))
    print_bins(deltas, [0, 1, 5, 10, 25, 50, 100, 200, 500],
               "absolute delta histogram (vehicles):")
    if pcts_sorted:
        print("\npercentage change (links with no-EE volume > 0: %d)"
              % len(pcts_sorted))
        print("  percentiles: p50 %.2f%%, p75 %.2f%%, p90 %.2f%%, "
              "p95 %.2f%%, p99 %.2f%%, max %.1f%%"
              % (percentile(pcts_sorted, 0.50),
                 percentile(pcts_sorted, 0.75),
                 percentile(pcts_sorted, 0.90),
                 percentile(pcts_sorted, 0.95),
                 percentile(pcts_sorted, 0.99), pcts_sorted[-1]))
        print_bins(pcts, [-25, -10, -5, -1, 0, 1, 5, 10, 25, 50, 100],
                   "percentage delta histogram (%):")

    ee_counts = {}
    if args.ee_agents:
        ee_counts, n_ee = load_ee_link_counts(args.ee_agents)
        total_ee_veh = sum(ee_counts.values())
        print("\nground truth from %s: %d EE agents, %d links carry EE, "
              "%d EE link-traversals total"
              % (args.ee_agents, n_ee, len(ee_counts), total_ee_veh))
        ee_vals = sorted(ee_counts.values())
        print("  EE vehicles per EE link: p50 %d, p90 %d, p99 %d, max %d"
              % (percentile(ee_vals, 0.50), percentile(ee_vals, 0.90),
                 percentile(ee_vals, 0.99), ee_vals[-1]))
        print("  cutoff check (flag link as EE if delta > cutoff):")
        print("    cutoff | flagged | true EE captured | false positives "
              "| EE vehicles captured")
        for cutoff in (0, 5, 10, 25, 50, 100, 200):
            flagged = [r for r in rows if r[3] > cutoff]
            captured = [r for r in flagged if ee_counts.get(r[0], 0) > 0]
            veh_captured = sum(ee_counts.get(r[0], 0) for r in flagged)
            print("    %6d | %7d | %5d of %d | %7d | %.1f%%"
                  % (cutoff, len(flagged), len(captured), len(ee_counts),
                     len(flagged) - len(captured),
                     100.0 * veh_captured / total_ee_veh
                     if total_ee_veh else 0.0))

    out_csv = args.out + "_link_deltas.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["from_node_id", "to_node_id", "vol_noee", "vol_ee",
                  "delta", "pct_change"]
        if ee_counts:
            header.append("ee_vehicles")
        writer.writerow(header)
        for link, base, with_ee, delta, pct in sorted(
                rows, key=lambda r: r[3], reverse=True):
            record = [link[0], link[1], "%.1f" % base, "%.1f" % with_ee,
                      "%.1f" % delta,
                      "" if pct is None else "%.2f" % pct]
            if ee_counts:
                record.append(ee_counts.get(link, 0))
            writer.writerow(record)
    print("\nwrote %s (%d links, sorted by delta descending)"
          % (out_csv, len(rows)))

    save_plots(deltas_pos, pcts, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
generate_routes.py — Generate density-specific SUMO route files.

REVISED 2026-07-22 (monitoring-defense revision #1): grid enlarged from
5x5 (800x800m) to 6x6 (1km x 1km), both symmetric with 200m spacing
(netgenerate --grid.number=6 --grid.length=200). See config.py's
SPEED_CONFIG comment for the speed-range revision that motivated this.

Network: 6x6 Manhattan grid, 200m spacing, 1000x1000m
  Columns (x): A=0, B=200, C=400, D=600, E=800, F=1000
  Rows    (y): 0=0, 1=200, 2=400, 3=600, 4=800, 5=1000

Controller boundary: x=500 (between C and D columns, UNCHANGED from the
  5x5 grid -- the 6-column split happens to keep the same even 3/3
  divide, so main.py's hardcoded `future_x < 500` check and
  config.py's AP_TO_CONTROLLER mapping do not need to change)
  c1 domain: columns A, B, C  (x = 0..400)
  c2 domain: columns D, E, F  (x = 600..1000)

Boundary crossing edges: row count grew from 5 (0-4) to 6 (0-5), so there
are now 6 eastbound + 6 westbound crossing edges (12 total, up from 10
in the 5x5 grid):
  c1 -> c2: C0D0, C1D1, C2D2, C3D3, C4D4, C5D5
  c2 -> c1: D0C0, D1C1, D2C2, D3C3, D4C4, D5C5

IMPORTANT — route generation approach CHANGED from hand-picked edge
strings (5x5 version) to a graph-based generator (this version):
Hand-picking ~60 valid multi-edge routes by inspection does not scale
cleanly to a larger grid and is error-prone without being able to
validate edge IDs against an actual generated manhattan.net.xml in this
environment. Instead, routes are built programmatically by random walks
over the known grid adjacency structure, filtered by domain membership.
This is a pragmatic engineering choice for this revision, not a
literature convention -- report it as such if asked.

CALIBRATION STATUS: the target migration counts below (n_cross1/n_cross2
per density) are CARRIED OVER UNCHANGED from the 5x5-grid calibration
and are PLACEHOLDERS ONLY. They must be re-derived via Monte Carlo
against the new 6x6 grid + revised speed ranges (task: "Kalibrasi ulang
mu_mig(n) via Monte Carlo untuk topologi baru") before being trusted for
training or evaluation. Running this script now produces a STRUCTURALLY
VALID route file for the new grid, not a CALIBRATED one.

Usage:
  python3 generate_routes.py
  (run from simulation/sumo/, on a machine with SUMO installed so the
  companion manhattan.net.xml can be regenerated -- see
  regenerate_network.sh in this directory)
"""

import os
import random

# ---------------------------------------------------------------------------
# Grid definition
# ---------------------------------------------------------------------------

GRID_COLS = ["A", "B", "C", "D", "E", "F"]   # 6 columns, x = 0,200,...,1000
GRID_ROWS = list(range(6))                     # 6 rows,    y = 0,200,...,1000

# Domain split: first half of columns = c1, second half = c2.
# For 6 columns this is an even 3/3 split (A,B,C | D,E,F), boundary x=500,
# consistent with main.py's hardcoded `future_x < 500` check.
N_C1_COLS = len(GRID_COLS) // 2   # 3
BOUNDARY_COL_IDX = N_C1_COLS - 1  # index of last c1 column (C, idx=2)


def node_id(col_idx, row):
    return f"{GRID_COLS[col_idx]}{row}"


def domain_of(col_idx):
    return "c1" if col_idx < N_C1_COLS else "c2"


def edge_id(from_node, to_node):
    return f"{from_node}{to_node}"


def neighbors(col_idx, row):
    """Valid (col_idx, row) neighbors within grid bounds (4-connected)."""
    out = []
    if col_idx > 0:
        out.append((col_idx - 1, row))
    if col_idx < len(GRID_COLS) - 1:
        out.append((col_idx + 1, row))
    if row > 0:
        out.append((col_idx, row - 1))
    if row < len(GRID_ROWS) - 1:
        out.append((col_idx, row + 1))
    return out


def is_boundary_edge(col_idx_a, col_idx_b):
    """True if the edge between two column indices crosses the c1/c2 boundary."""
    return {col_idx_a, col_idx_b} == {BOUNDARY_COL_IDX, BOUNDARY_COL_IDX + 1}


# ---------------------------------------------------------------------------
# Route generation via random walk over the grid graph
# ---------------------------------------------------------------------------

def random_walk_route(rng, start_col, start_row, n_edges, allowed_domain=None,
                       force_first_edge_crossing=False, n_crossings_target=0):
    """
    Build a route of n_edges consecutive edges via random walk.

    allowed_domain: if set ('c1' or 'c2'), the walk stays within that
        domain's columns for every node visited (used for LOCAL routes).
    force_first_edge_crossing: if True, the first edge must be a boundary
        crossing edge (used for CROSS_1/CROSS_2 routes, so migration is
        detected even for late-departing vehicles).
    n_crossings_target: exact number of boundary crossings the full route
        must contain (0 for local, 1 for CROSS_1, 2 for CROSS_2).
    """
    for _attempt in range(200):
        col, row = start_col, start_row
        prev = None   # previous node visited, to forbid immediate reversal
        path_nodes = [(col, row)]
        crossings = 0
        edges = []
        ok = True

        for step in range(n_edges):
            candidates = neighbors(col, row)
            if allowed_domain is not None:
                candidates = [c for c in candidates if domain_of(c[0]) == allowed_domain]
            if step == 0 and force_first_edge_crossing:
                candidates = [c for c in candidates if is_boundary_edge(col, c[0])]

            # FIX (2026-07-22, found via real SUMO run): forbid immediately
            # reversing onto the edge just arrived from (e.g. B0->A0 then
            # A0->B0). netgenerate's grid junctions do not always provide a
            # turnaround connection between an edge and its exact opposite
            # direction, so a route containing this pattern is rejected by
            # SUMO at runtime with "No connection between edge X and edge Y"
            # -- this is a route-generation bug, not a network/env issue.
            # Prefer non-reversal candidates; only allow reversal as a last
            # resort if it is genuinely the sole option (should not happen
            # in this grid's interior, kept only as a safety fallback so the
            # walk cannot deadlock).
            if prev is not None:
                non_reversal = [c for c in candidates if c != prev]
                if non_reversal:
                    candidates = non_reversal

            if not candidates:
                ok = False
                break

            nxt = rng.choice(candidates)
            if is_boundary_edge(col, nxt[0]):
                crossings += 1
            edges.append(edge_id(node_id(col, row), node_id(*nxt)))
            prev = (col, row)
            col, row = nxt
            path_nodes.append((col, row))

        if ok and crossings == n_crossings_target:
            return " ".join(edges)

    return None  # could not build a valid route after N attempts


def build_route_pool(rng, n_edges=3, pool_size=40):
    """Generate pools of LOCAL (c1/c2) and CROSSING (1x/2x) routes."""
    c1_local, c2_local, cross1, cross2 = [], [], [], []

    all_nodes = [(c, r) for c in range(len(GRID_COLS)) for r in GRID_ROWS]

    def fill(pool, target_n, allowed_domain, force_cross, n_cross):
        tries = 0
        while len(pool) < target_n and tries < target_n * 50:
            tries += 1
            col, row = rng.choice(all_nodes)
            if allowed_domain is not None and domain_of(col) != allowed_domain:
                continue
            route = random_walk_route(
                rng, col, row, n_edges,
                allowed_domain=allowed_domain,
                force_first_edge_crossing=force_cross,
                n_crossings_target=n_cross,
            )
            if route and route not in pool:
                pool.append(route)

    fill(c1_local, pool_size, "c1", False, 0)
    fill(c2_local, pool_size, "c2", False, 0)
    # Crossing routes are allowed to touch both domains after the first edge.
    fill(cross1, pool_size, None, True, 1)
    fill(cross2, pool_size, None, True, 2)

    return c1_local, c2_local, cross1, cross2


# Explicit vType, ADDED 2026-07-22 (examiner question: "apakah kecepatan
# kendaraan konstan? tidak mungkin kalau berbelok kecepatannya tinggi").
# Previously no <vType> was defined at all, so SUMO fell back to its
# built-in defaults implicitly -- meaning nobody could point to a concrete
# accel/decel/tau value if asked. Values below ARE those same SUMO
# defaults (Krauss car-following model; see SUMO's official "Car-Following
# Models" documentation) made explicit for reproducibility/citability, not
# a changed driving-behaviour model:
#   accel=2.6 m/s^2, decel=4.5 m/s^2 -- typical passenger-car figures, SUMO
#     default since early versions.
#   sigma=0.5 -- driver imperfection (0=perfect, 1=very imprecise), SUMO default.
#   tau=1.0 s -- desired minimum time headway to the leading vehicle, SUMO default.
#   length=5 m, minGap=2.5 m -- typical passenger car + following gap, SUMO default.
# Combined with the traci_manager.py fix that stopped forcing an explicit
# setSpeed() every step (2026-07-22), this vType's accel/decel/tau now
# actually determine vehicle dynamics: SUMO's car-following/junction model
# uses them to compute a lower actual speed while turning at an
# intersection, even though each vehicle's maxSpeed (the upper bound, set
# via traci.vehicle.setMaxSpeed() at runtime -- see traci_manager.py) may
# be high. This is what makes turning-speed reduction real instead of
# theoretical.
VTYPE_XML = (
    '    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" tau="1.0" '
    'length="5" minGap="2.5"/>'
)


def build_route_xml(vehicles):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
        ' xsi:noNamespaceSchemaLocation='
        '"http://sumo.dlr.de/xsd/routes_file.xsd">',
        VTYPE_XML,
    ]
    for vid, (depart, edges) in enumerate(vehicles):
        lines.append(f'    <vehicle id="{vid}" type="car" depart="{depart:.2f}">')
        lines.append(f'        <route edges="{edges}"/>')
        lines.append('    </vehicle>')
    lines.append('</routes>')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Density-specific generation
#
# REPLACED 2026-07-24: this used to pre-populate each route file with a
# FIXED BATCH of `density` vehicles, each departing 3s apart. That
# guaranteed every vehicle eventually entered the simulation, but said
# nothing about how many were on the road AT THE SAME TIME -- and by
# Little's Law (concurrent = insertion_rate x avg_trip_duration), the
# realised CONCURRENT vehicle count came out far below the density label
# (e.g. "150" scenarios averaged ~27-55 concurrent vehicles, not 150 --
# verified directly from results/*.csv's "vehicles" column). Since
# vehicle_count = len(veh_ids) is state feature [0] and the basis of
# every density-conditioned calibration in this thesis (MIG_INTENSITY/
# MIG_EXPONENT, ALPHA/BETA/KAPPA, RISK_LAMBDA), that mismatch meant the
# density label did not mean what the RL state/cost model assumed it
# meant.
#
# FIX: vehicle insertion is now handled at RUNTIME by
# simulation/traci_manager.py's maintain_vehicle_density(), a closed-loop
# controller that tops up the active count toward the target every
# simulation step (reusing build_route_pool() above for route realism).
# Route FILES therefore no longer need to declare any <vehicle> elements
# at all -- they only need to declare the <vType> so SUMO's config/schema
# stays valid. The three routes_{50,100,150}.rou.xml files are kept
# (rather than switching to one shared file) purely so existing tooling
# that references them by name (start_sumo()'s route_file path) does not
# need to change -- their CONTENT is now identical regardless of density;
# the actual density comes entirely from target_density passed to
# maintain_vehicle_density() at runtime.
# ---------------------------------------------------------------------------

def generate_empty_route_file():
    """Vehicle-free route file: only the shared <vType>. Density is
    controlled at runtime by traci_manager.maintain_vehicle_density()."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
        ' xsi:noNamespaceSchemaLocation='
        '"http://sumo.dlr.de/xsd/routes_file.xsd">',
        VTYPE_XML,
        '</routes>',
    ]
    return '\n'.join(lines)


def count_crossings(route_edges):
    n = 0
    for col_idx in range(len(GRID_COLS) - 1):
        if is_boundary_edge(col_idx, col_idx + 1):
            for row in GRID_ROWS:
                a = node_id(col_idx, row)
                b = node_id(col_idx + 1, row)
                n += route_edges.count(edge_id(a, b)) + route_edges.count(edge_id(b, a))
    return n


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    xml = generate_empty_route_file()

    # Content is identical for every density now (vType only -- see the
    # "Density-specific generation" comment above) -- three files are kept
    # only so start_sumo()'s existing routes_{vc}.rou.xml path convention
    # doesn't need to change.
    for density in [50, 100, 150]:
        out_path = os.path.join(out_dir, f"routes_{density}.rou.xml")
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(xml)
        print(f"  density={density:3d}: wrote vType-only seed file -> {out_path} "
              f"(actual vehicles injected at runtime by "
              f"traci_manager.maintain_vehicle_density())")


if __name__ == '__main__':
    print("Generating vType-only SUMO route files for the 6x6 (1km x 1km) grid "
          "(density is now runtime-controlled, see traci_manager.py)...")
    main()
    print("Done.")
    print("Copy routes_50/100/150.rou.xml to the Linux machine after running")
    print("regenerate_network.sh to rebuild manhattan.net.xml for the new grid.")

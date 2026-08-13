#!/bin/bash
# regenerate_network.sh
#
# Regenerates manhattan.net.xml for the REVISED 6x6 (1km x 1km) grid.
# Run this on the machine where SUMO is actually installed (this file
# cannot be generated inside the assistant's sandbox -- netgenerate is a
# compiled SUMO binary, not installable there within the tool time limit).
#
# Revision context (2026-07-22, monitoring-defense revision #1):
#   OLD: --grid.number=5 --grid.length=200  -> 5x5 junctions, 800x800m
#   NEW: --grid.number=6 --grid.length=200  -> 6x6 junctions, 1000x1000m
# grid.length (200m spacing) is UNCHANGED -- only the grid is extended by
# one more row/column in each direction, per the examiner's request to
# enlarge the simulated area while keeping the topology symmetric.
#
# default.speed is also raised from 13.9 m/s (the OLD edge speed limit,
# which was actually lower than the old SPEED_CONFIG high-mobility range
# of 15-25 m/s -- an inconsistency in the original setup) to 10 m/s,
# comfortably above the REVISED SPEED_CONFIG high-mobility max of 9 m/s,
# so vehicles are never asked to exceed the road's nominal speed limit.

set -e

cd "$(dirname "$0")"

netgenerate \
    --grid \
    --grid.number=6 \
    --grid.length=200 \
    --default.lanenumber=2 \
    --default.speed=10 \
    --output-file=manhattan.net.xml

echo "manhattan.net.xml regenerated: 6x6 grid, 1000x1000m, columns A-F, rows 0-5."
echo ""
echo "Next steps:"
echo "  1. python3 generate_routes.py   # rebuild routes_50/100/150.rou.xml for the new grid"
echo "  2. Sanity-check manhattan.sumocfg still points to the right route files"
echo "  3. Open in sumo-gui to visually confirm the 6x6 layout before running training"
echo "     (this visual check can double as the GUI screenshot needed for the"
echo "     examiner's question about seeing SUMO's GUI during simulation)"

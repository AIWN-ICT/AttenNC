"""Static topology, link quality, and node-position configuration."""

import numpy as np

# Example topology with 8 nodes and 3 parallel source paths.
node_num = 8
parallel_path = 3
max_nb = 2
neighbor_matrix = np.zeros((node_num, node_num))
neighbor_matrix[0][1] = 1
neighbor_matrix[0][2] = 1
neighbor_matrix[0][3] = 1
neighbor_matrix[1][4] = 1
neighbor_matrix[1][5] = 1
neighbor_matrix[2][5] = 1
neighbor_matrix[2][6] = 1
neighbor_matrix[3][6] = 1
neighbor_matrix[4][7] = 1
neighbor_matrix[5][7] = 1
neighbor_matrix[6][7] = 1
links = np.zeros((node_num, node_num))
links[0][1] = 0.77
links[0][2] = 0.76
links[0][3] = 0.77
links[1][4] = 0.75
links[1][5] = 0.76
links[2][5] = 0.76
links[2][6] = 0.77
links[3][6] = 0.78
links[4][7] = 0.77
links[5][7] = 0.75
links[6][7] = 0.76

# Node coordinates for propagation-delay calculation (unit: meters).
node_positions = {
    0: [0, 0],
    1: [100, 100],
    2: [100, 0],
    3: [100, -100],
    4: [200, 100],
    5: [200, 0],
    6: [200, -100],
    7: [300, 0],
}

# --------------------------------------------------------------------------- #
# Optional paper topologies (Fig. 5 of the AttenNC paper).
#
# The block above is the default 8-node example kept byte-for-byte for the
# released checkpoints.  Set ATTNC_TOPOLOGY=n5|n6|n15|n20 to replace it with a
# paper topology, where every link is an erasure channel with PER=ATTNC_PER
# (default 0.05).  ATTNC_TOPOLOGY=n6 reproduces the same 8-node graph as the
# default, but with uniform link success probability 1 - PER.
# --------------------------------------------------------------------------- #
import os as _os

_SELECTED_TOPOLOGY = _os.environ.get("ATTNC_TOPOLOGY", "").strip().lower()
if _SELECTED_TOPOLOGY:
    from config_topology_paper import build as _build_paper_topology

    (
        node_num,
        parallel_path,
        max_nb,
        neighbor_matrix,
        links,
        node_positions,
    ) = _build_paper_topology(_SELECTED_TOPOLOGY)




# --------------------------------------------------------------------------- #
# TDMA frame schedule derived from the topology (no hand-written table needed).
#
# ``config.FRAME_SLOT`` remains as a legacy fallback: set ATTNC_FRAME_SLOT=manual
# to keep using it.  Otherwise ``config_parser`` picks up this derived schedule,
# which reproduces the legacy 8-node assignment exactly while also covering any
# other topology size.
# --------------------------------------------------------------------------- #
from topology_utils import derive_frame_slot as _derive_frame_slot

FRAME_SLOT = _derive_frame_slot(node_num, neighbor_matrix)

"""Topologies of the AttenNC paper (Fig. 5) as selectable configurations.

The paper evaluates four multi-hop configurations with different numbers of relay
nodes, ``N in {5, 6, 15, 20}``:

* ``n6``  - Fig. 5(a), the 8-node topology used by the released checkpoints.
* ``n15`` - Fig. 5(b), training topology of the medium-scale experiments.
* ``n5``  - Fig. 5(c), unseen small-scale test topology.
* ``n20`` - Fig. 5(d), unseen large-scale test topology (approximate
  reconstruction from the figure; see ``N20_NOTE``).

Node numbering follows the repository convention: node 0 is the source ``S``,
nodes 1..N are the relays ``R1..RN``, node N+1 is the destination ``D``.

The paper models every link as an independent packet-erasure channel with a
packet error rate ``PER``; ``build()`` therefore sets all link success
probabilities to ``1 - PER``.  Select a topology with ``ATTNC_TOPOLOGY`` and the
error rate with ``ATTNC_PER`` (default 0.05).
"""

from __future__ import annotations

import os

import numpy as np

# (relay_id, downstream_id) pairs with relay ids 1..N and D = N + 1.
PAPER_EDGES = {
    # Fig. 5(a): S -> {R1,R2,R3}; R1 -> {R4,R5}; R2 -> {R5,R6}; R3 -> {R6};
    # {R4,R5,R6} -> D.  This is exactly the legacy topology of this repository.
    "n6": [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5),
        (2, 5), (2, 6),
        (3, 6),
        (4, 7), (5, 7), (6, 7),
    ],
    # Fig. 5(c): six-hop diamond; R2 forwards straight to D.
    "n5": [
        (0, 1), (0, 2), (0, 3),
        (1, 4),
        (2, 6),
        (3, 5),
        (4, 6), (5, 6),
    ],
    # Fig. 5(b): 6 relay stages, cross links at stages 3-5.
    "n15": [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5),
        (2, 5),
        (3, 6),
        (4, 7),
        (5, 8),
        (6, 8), (6, 9),
        (7, 10), (7, 11),
        (8, 11), (8, 12),
        (9, 12),
        (10, 13),
        (11, 15), (11, 16),
        (12, 14),
        (13, 16),
        (14, 15),
        (15, 16),
    ],
    # Fig. 5(d): large-scale unseen topology.  Edges were reconstructed visually
    # from the figure, so a few links may differ from the exact instance used in
    # the paper; the degree profile (relay out-degree <= 4) is preserved.
    "n20": [
        (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 5), (1, 6), (1, 7),
        (2, 7),
        (3, 8),
        (4, 9),
        (5, 10),
        (6, 10), (6, 15),
        (7, 11),
        (8, 11),
        (9, 12), (9, 13),
        (10, 14), (10, 15), (10, 16),
        (11, 16), (11, 17),
        (12, 17),
        (13, 17),
        (14, 18),
        (15, 21),
        (16, 20), (16, 21),
        (17, 19),
        (18, 21),
        (19, 20),
        (20, 21),
    ],
}

N20_NOTE = "N=20 edges are an approximate reconstruction from Fig. 5(d)."

# Source out-degree (parallel branches) and maximum relay out-degree.
PAPER_PARALLEL_PATH = {"n5": 3, "n6": 3, "n15": 3, "n20": 4}
PAPER_MAX_NB = {"n5": 1, "n6": 2, "n15": 2, "n20": 3}

# Physical layout used for the propagation-delay model (unit: meters).
LAYER_SPACING_M = 100.0
NODE_SPACING_M = 100.0


def available_topologies():
    """Return the topology names that can be selected by ``ATTNC_TOPOLOGY``."""
    return sorted(PAPER_EDGES)


def _layers(node_num, edges):
    """Assign a hop layer to every node (longest-path layering from the source)."""
    layer = {0: 0}
    for _ in range(node_num):
        changed = False
        for src, dst in edges:
            candidate = layer.get(src, 0) + 1
            if candidate > layer.get(dst, -1):
                layer[dst] = candidate
                changed = True
        if not changed:
            break
    return layer


def build_frame_slot(node_num, edges):
    """Derive a TDMA frame schedule for a paper topology.

    Mirrors the pattern of the legacy 8-node ``FRAME_SLOT`` in ``config.py``:
    the destination does not transmit, the source gets slot 1, and every relay
    gets one slot (two when it has more than one downstream neighbour).

    Args:
        node_num: Total number of nodes (source + relays + destination).
        edges: ``(src, dst)`` pairs of the topology.

    Returns:
        dict: ``node_id -> list of slot indices``.
    """
    destination = node_num - 1
    out_degree = {node: 0 for node in range(node_num)}
    for src, _dst in edges:
        out_degree[src] += 1

    frame_slot = {destination: [0], 0: [1]}
    slot = 2
    for node in range(1, destination):
        slots = [slot]
        slot += 1
        if out_degree.get(node, 0) >= 2:
            slots.append(slot)
            slot += 1
        frame_slot[node] = slots
    return frame_slot


def build(name, per=None):
    """Build ``(node_num, parallel_path, max_nb, matrix, links, positions)``.

    Args:
        name: One of :func:`available_topologies`.
        per: Packet error rate of the erasure channel; defaults to the
            ``ATTNC_PER`` environment variable (0.05 when unset).

    Returns:
        tuple: ``node_num``, ``parallel_path``, ``max_nb``, ``neighbor_matrix``,
        ``links`` (success probabilities ``1 - PER``) and ``node_positions``.
    """
    key = str(name).strip().lower()
    if key not in PAPER_EDGES:
        raise ValueError(f"unknown topology {name!r}; choose from {available_topologies()}")

    if per is None:
        per = float(os.environ.get("ATTNC_PER", "0.05"))
    per = float(per)
    if not 0.0 <= per < 1.0:
        raise ValueError(f"PER must be in [0, 1), got {per}")

    edges = PAPER_EDGES[key]
    relay_count = max(max(src, dst) for src, dst in edges)
    node_num = relay_count + 1
    destination = node_num - 1

    neighbor_matrix = np.zeros((node_num, node_num))
    links = np.zeros((node_num, node_num))
    for src, dst in edges:
        neighbor_matrix[src][dst] = 1
        links[src][dst] = 1.0 - per

    layer = _layers(node_num, edges)
    per_layer = {}
    for node in range(node_num):
        per_layer.setdefault(layer.get(node, 0), []).append(node)

    node_positions = {}
    for depth, nodes in per_layer.items():
        nodes = sorted(nodes)
        for index, node in enumerate(nodes):
            offset = (index - (len(nodes) - 1) / 2.0) * NODE_SPACING_M
            node_positions[node] = [LAYER_SPACING_M * depth, offset]
    node_positions[destination] = [LAYER_SPACING_M * max(layer.values()), 0.0]

    return (
        node_num,
        PAPER_PARALLEL_PATH[key],
        PAPER_MAX_NB[key],
        neighbor_matrix,
        links,
        node_positions,
    )

"""Tests for the topology-derived TDMA frame schedule.

The schedule used to be hand-written in ``config.py`` and only covered 8 nodes;
``topology_utils.derive_frame_slot`` now derives it from the adjacency matrix so
that arbitrary topology sizes (e.g. the paper's N = 5/15/20 graphs) work.

Run directly (``python3 tests/test_frame_slot.py``) or with pytest.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import config  # noqa: E402
import config_topology  # noqa: E402
from topology_utils import derive_frame_slot  # noqa: E402


def _schedule_from_edges(node_num, edges):
    matrix = np.zeros((node_num, node_num))
    for src, dst in edges:
        matrix[src][dst] = 1
    return derive_frame_slot(node_num, matrix)


def test_matches_legacy_hand_written_schedule():
    """The rule reproduces the legacy 8-node FRAME_SLOT exactly."""
    derived = derive_frame_slot(config_topology.node_num, config_topology.neighbor_matrix)
    assert derived == config.FRAME_SLOT, f"derived {derived} != legacy {config.FRAME_SLOT}"


def test_every_node_gets_a_slot_except_destination():
    """Relays and the source transmit; the destination never does."""
    node_num = config_topology.node_num
    schedule = derive_frame_slot(node_num, config_topology.neighbor_matrix)
    destination = node_num - 1
    assert schedule[destination] == [0]
    for node in range(destination):
        assert schedule[node], f"node {node} has no transmit slot"


def test_slots_are_unique_and_contiguous_from_one():
    """Each slot belongs to exactly one node and numbering starts at 1."""
    schedule = derive_frame_slot(config_topology.node_num, config_topology.neighbor_matrix)
    used = [slot for slots in schedule.values() for slot in slots if slot > 0]
    assert len(used) == len(set(used)), "slot assigned to more than one node"
    assert sorted(used) == list(range(1, len(used) + 1))


def test_paper_topologies_have_complete_schedules():
    """N = 5/15/20 graphs (Fig. 5) schedule every relay."""
    topologies = {
        "n5": [
            (0, 1), (0, 2), (0, 3), (1, 4), (2, 6), (3, 5), (4, 6), (5, 6),
        ],
        "n15": [
            (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 5), (3, 6), (4, 7),
            (5, 8), (6, 8), (6, 9), (7, 10), (7, 11), (8, 11), (8, 12),
            (9, 12), (10, 13), (11, 15), (11, 16), (12, 14), (13, 16),
            (14, 15), (15, 16),
        ],
        "n20": [
            (0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7), (2, 7),
            (3, 8), (4, 9), (5, 10), (6, 10), (6, 15), (7, 11), (8, 11),
            (9, 12), (9, 13), (10, 14), (10, 15), (10, 16), (11, 16),
            (11, 17), (12, 17), (13, 17), (14, 18), (15, 21), (16, 20),
            (16, 21), (17, 19), (18, 21), (19, 20), (20, 21),
        ],
    }
    for name, edges in topologies.items():
        node_num = max(max(src, dst) for src, dst in edges) + 1
        schedule = _schedule_from_edges(node_num, edges)
        destination = node_num - 1
        assert schedule[destination] == [0], name
        for node in range(destination):
            assert schedule[node], f"{name}: node {node} has no transmit slot"


def test_slots_scale_with_upstream_branches():
    """A relay fed by two upstream links receives two slots."""
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
    schedule = _schedule_from_edges(5, edges)
    assert len(schedule[3]) == 2, schedule
    assert len(schedule[1]) == 1 and len(schedule[2]) == 1


def test_slot_cap_is_respected():
    """The per-node cap prevents a huge in-degree from monopolising the frame."""
    node_num = 8
    matrix = np.zeros((node_num, node_num))
    for src in range(1, node_num - 1):
        matrix[src][node_num - 1] = 1       # destination has in-degree 5
        matrix[0][src] = 1
    matrix[node_num - 1][0] = 0
    schedule = derive_frame_slot(node_num, matrix, max_slots_per_node=2)
    for node in range(1, node_num - 1):
        assert len(schedule[node]) <= 2


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"ok  {name}")
    print("all tests passed")

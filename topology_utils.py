"""Topology helpers for neighbor lookup and TDMA slot expansion."""


def getneighborNum(nodelist, nb_M, node_id):
    """Return next-hop neighbor ids for ``node_id`` according to the neighbor matrix."""
    num = []
    for i in range(node_id + 1, len(nb_M)):
        if nb_M[node_id][i] == 1:
            num.append(i)
    return num


def derive_frame_slot(node_num, neighbor_matrix, destination_id=None, max_slots_per_node=4):
    """Derive a TDMA frame schedule from the topology itself.

    The legacy hand-written ``FRAME_SLOT`` in ``config.py`` gives the destination
    no slot, the source slot 1, and allocates one slot per *upstream branch* of a
    relay (a relay with in-degree ``d`` gets ``d`` slots, at least one).  This
    function reproduces exactly that rule, so it matches the hand-written 8-node
    schedule while also working for any other topology and node count.

    Args:
        node_num: Total number of nodes (source + relays + destination).
        neighbor_matrix: Directed adjacency matrix, ``neighbor_matrix[a][b] == 1``
            when node ``a`` may transmit to node ``b``.
        destination_id: Index of the destination node; defaults to ``node_num - 1``.
        max_slots_per_node: Upper bound on slots handed to one node, so a node
            with a very large in-degree cannot monopolise the frame.

    Returns:
        dict: ``node_id -> list of slot indices``; slot 0 means "never sends".
    """
    destination = node_num - 1 if destination_id is None else int(destination_id)
    in_degree = [0] * node_num
    for src in range(node_num):
        row = neighbor_matrix[src]
        for dst in range(node_num):
            if row[dst]:
                in_degree[dst] += 1

    frame_slot = {destination: [0], 0: [1]}
    slot = 2
    for node in range(1, node_num):
        if node == destination:
            continue
        slots_for_node = min(max(1, in_degree[node]), max_slots_per_node)
        frame_slot[node] = list(range(slot, slot + slots_for_node))
        slot += slots_for_node
    return frame_slot


def get_tdma_slot_schedule(frame_slot, node_num):
    """Return per-slot TDMA schedule as a list of ``(slot, node_id)`` pairs.

    ``FRAME_SLOT`` follows the FQF style: ``node_id -> one slot or a list of slots``.
    Slot 0 means the node has no active send slot.

    Important behavior:
    - A node with multiple active slots appears multiple times in one TDMA frame.
    - If no TDMA config is given, keep the old node-id order fallback by mapping
      to pseudo-slots ``1..node_num``.
    """
    if not frame_slot:
        return [(idx + 1, idx) for idx in range(node_num)]

    slot_node_pairs = []
    for node_id in range(node_num):
        slots = frame_slot.get(node_id, [])
        if not isinstance(slots, (list, tuple, set)):
            slots = [slots]

        active_slots = sorted({int(slot) for slot in slots if int(slot) > 0})
        for slot in active_slots:
            slot_node_pairs.append((slot, node_id))

    if not slot_node_pairs:
        return [(idx + 1, idx) for idx in range(node_num)]

    slot_node_pairs.sort(key=lambda x: (x[0], x[1]))
    return slot_node_pairs

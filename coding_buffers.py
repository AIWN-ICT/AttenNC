"""Helpers for per-generation coding buffers and neighbor-state caches."""

import math
import time

import numpy as np

try:
    from .topology_utils import getneighborNum
except ImportError:
    from topology_utils import getneighborNum


# Coding vectors in this simulator are XOR-based combinations of source packets,
# i.e. their coefficients live in GF(2). Rank/decode decisions must therefore be
# evaluated in that finite field instead of over the reals: floating-point
# SVD-based rank (``np.linalg.matrix_rank``) reports the three GF(2) vectors
# [1, 1, 0], [1, 0, 1] and [0, 1, 1] as rank 3, although they sum to zero modulo
# 2 and hence span only a rank-2 subspace.
CODING_FIELD_SIZE = 2


def is_prime(value):
    """Return True when the integer ``value`` is a prime number."""
    if value < 2:
        return False
    for divisor in range(2, math.isqrt(value) + 1):
        if value % divisor == 0:
            return False
    return True


def finite_field_rank(matrix, field_size=CODING_FIELD_SIZE):
    """Compute the matrix rank over the prime field GF(field_size).

    Gaussian elimination is performed in the finite field: rows are swapped to
    find a pivot, the pivot row is normalised with its modular inverse, and all
    other rows are reduced modulo ``field_size``. ``field_size`` must be prime so
    that every non-zero field element has an inverse; the default GF(2) matches
    the XOR-based coding vectors used by the simulator.

    Args:
        matrix: 1-D vector or 2-D matrix of finite integers (integral floats are
            accepted), each entry being a GF(field_size) coefficient.
        field_size: Size of the prime field, 2 by default.

    Returns:
        int: Rank of ``matrix`` over GF(field_size).

    Raises:
        ValueError: If ``field_size`` is not a prime >= 2, or if ``matrix`` is
            not a finite, integer-valued 1-D/2-D array.
    """
    modulus = int(field_size)
    if modulus < 2 or not is_prime(modulus):
        raise ValueError(
            f"field_size={field_size} 必须是大于等于 2 的素数，当前实现仅支持素域 GF(p)"
        )

    array = np.asarray(matrix)
    if array.size == 0:
        return 0
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("matrix 必须是二维矩阵")
    if not np.all(np.isfinite(array)) or not np.all(array == np.rint(array)):
        raise ValueError("有限域矩阵中的元素必须是有限整数")

    reduced = np.mod(array.astype(np.int64), modulus)
    row_count, column_count = reduced.shape
    rank = 0

    for column in range(column_count):
        pivot_candidates = np.flatnonzero(reduced[rank:, column])
        if pivot_candidates.size == 0:
            continue

        pivot_row = rank + int(pivot_candidates[0])
        if pivot_row != rank:
            reduced[[rank, pivot_row]] = reduced[[pivot_row, rank]]

        # Normalise the pivot to 1 and eliminate this column from every other row.
        pivot_inverse = pow(int(reduced[rank, column]), -1, modulus)
        reduced[rank] = (reduced[rank] * pivot_inverse) % modulus

        column_values = reduced[:, column].copy()
        column_values[rank] = 0
        rows_to_reduce = np.flatnonzero(column_values)
        if rows_to_reduce.size:
            reduced[rows_to_reduce] = (
                reduced[rows_to_reduce]
                - np.outer(column_values[rows_to_reduce], reduced[rank])
            ) % modulus

        rank += 1
        if rank == row_count:
            break

    return rank


def get_generation_buffer(node, generation_id):
    """Return the per-generation coding buffer for a node.

    The destination must evaluate decodability only within one network-coding
    generation. Keeping a global aggregate datamemory for compatibility is fine,
    but rank/decode decisions should use this per-generation buffer.
    """
    if not hasattr(node, 'generation_datamemory'):
        node.generation_datamemory = {}
    return node.generation_datamemory.setdefault(generation_id, [])


def generation_rank(node, generation_id, field_size=CODING_FIELD_SIZE):
    """Return the GF(field_size) rank of the packets stored for one generation.

    The rank is evaluated with finite-field Gaussian elimination rather than the
    real-valued ``np.linalg.matrix_rank`` SVD estimate, so decodability matches
    the actual XOR-based GF(2) decoding of the destination node.
    """
    return finite_field_rank(get_generation_buffer(node, generation_id), field_size)


def generation_unique_source_packet_count(node, generation_id):
    """Return number of unique source-emission indices seen for one generation."""
    if not hasattr(node, 'generation_source_packet_indices'):
        node.generation_source_packet_indices = {}
    return len(node.generation_source_packet_indices.setdefault(generation_id, set()))


def aggregate_generation_packet_count(node):
    """Count packets across all generation-specific buffers for a node."""
    if hasattr(node, 'generation_datamemory') and node.generation_datamemory:
        return sum(len(buffer) for buffer in node.generation_datamemory.values())
    return len(node.datamemory)


def calculate_decode_compute_delay_us(K, decode_start_wall_time, use_measured_decode_delay, delay_coefficient_us, time_unit):
    """Return destination decoding computation delay in simulation microseconds."""
    if use_measured_decode_delay:
        return (time.time() - decode_start_wall_time) * time_unit
    return delay_coefficient_us * (K ** 3)


def ensure_neighbor_receivememory_views(nodelist, nb_M, R, K):
    """Ensure every node keeps a local ACK-based view of each next-hop neighbor buffer.

    neighbor_receivememory_views[u][v] is node u's local cached estimate of next-hop
    neighbor v's receivememory. The cache is updated only when v ACKs a successful
    reception from u; on NACK/loss the cache remains unchanged.
    """
    for node_id, node in enumerate(nodelist):
        if not hasattr(node, 'neighbor_receivememory_views'):
            node.neighbor_receivememory_views = {}
        if not hasattr(node, 'neighbor_receivelen_views'):
            node.neighbor_receivelen_views = {}
        for next_hop in getneighborNum(nodelist, nb_M, node_id):
            if next_hop not in node.neighbor_receivememory_views:
                node.neighbor_receivememory_views[next_hop] = np.zeros((R, K))
            if next_hop not in node.neighbor_receivelen_views:
                node.neighbor_receivelen_views[next_hop] = 0


def get_local_neighbor_receivememory(nodelist, nb_M, node_id, next_hop, R, K):
    """Return node_id's cached receive-memory view for the selected next hop."""
    ensure_neighbor_receivememory_views(nodelist, nb_M, R, K)
    return nodelist[node_id].neighbor_receivememory_views[next_hop]


def sync_local_neighbor_receivememory_on_ack(nodelist, nb_M, ack_node, R, K):
    """Refresh local neighbor-buffer views when ack_node ACKs a successful reception."""
    ensure_neighbor_receivememory_views(nodelist, nb_M, R, K)
    for observer_id, observer in enumerate(nodelist):
        if ack_node in getneighborNum(nodelist, nb_M, observer_id):
            observer.neighbor_receivememory_views[ack_node] = nodelist[ack_node].receivememory.copy()
            observer.neighbor_receivelen_views[ack_node] = nodelist[ack_node].receivelen

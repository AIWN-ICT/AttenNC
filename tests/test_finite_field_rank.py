"""Unit tests for the finite-field rank used by decode/reward decisions.

Run directly (``python3 tests/test_finite_field_rank.py``) or with pytest.
The module only depends on numpy and ``coding_buffers``, so it does not need
torch, simpy, or a GPU.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coding_buffers import CODING_FIELD_SIZE, finite_field_rank, generation_rank, get_generation_buffer  # noqa: E402


class _FakeNode:
    """Minimal stand-in exposing the per-generation coding buffer."""


def test_gf2_rank_differs_from_real_rank():
    """Three GF(2) vectors that sum to zero span rank 2, not rank 3."""
    matrix = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    assert finite_field_rank(matrix, 2) == 2
    assert int(np.linalg.matrix_rank(np.array(matrix, dtype=float))) == 3


def test_gf3_rank_uses_modular_arithmetic():
    """A determinant that vanishes modulo 3 lowers the rank from 2 to 1."""
    assert finite_field_rank([[1, 2], [2, 1]], 3) == 1
    assert finite_field_rank([[1, 2], [2, 1]], 5) == 2


def test_gf2_rank_matches_bitmask_reference():
    """Random GF(2) matrices agree with an independent bitmask elimination."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        matrix = rng.integers(0, 2, size=(rng.integers(1, 7), rng.integers(1, 7)))
        basis = {}
        expected = 0
        for row in matrix:
            mask = 0
            for column, value in enumerate(row):
                if int(value) % 2:
                    mask |= 1 << column
            while mask:
                pivot = mask.bit_length() - 1
                if pivot in basis:
                    mask ^= basis[pivot]
                else:
                    basis[pivot] = mask
                    expected += 1
                    break
        assert finite_field_rank(matrix, 2) == expected


def test_edge_cases():
    """Empty, zero, identity, 1-D, and float inputs are handled."""
    assert finite_field_rank([], 2) == 0
    assert finite_field_rank(np.zeros((0, 5)), 2) == 0
    assert finite_field_rank(np.zeros((3, 4)), 2) == 0
    assert finite_field_rank(np.eye(4), 2) == 4
    assert finite_field_rank([1, 0, 1], 2) == 1
    assert finite_field_rank([[1.0, 0.0], [0.0, 1.0]], 2) == 2
    # 3 == 1 (mod 2): entries are reduced before elimination.
    assert finite_field_rank([[3, 0], [0, 3]], 2) == 2


def test_invalid_inputs_raise():
    """Non-prime fields and non-integral matrices are rejected."""
    for field_size in (0, 1, 4, 6):
        try:
            finite_field_rank([[1, 0]], field_size)
        except ValueError:
            continue
        raise AssertionError(f"field_size={field_size} should be rejected")
    for bad_matrix in ([[0.5, 1.0]], [[np.nan]], [[np.inf]]):
        try:
            finite_field_rank(bad_matrix, 2)
        except ValueError:
            continue
        raise AssertionError(f"matrix {bad_matrix} should be rejected")


def test_generation_rank_is_per_generation_and_finite_field():
    """generation_rank reads only the requested generation and uses GF(2)."""
    node = _FakeNode()
    buffer = get_generation_buffer(node, 0)
    rows = ([1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1])
    for row in rows:
        buffer.append(np.array(row, dtype=np.float64))
    # The first three rows sum to zero modulo 2 -> rank 3 over GF(2), rank 4 over R.
    assert generation_rank(node, 0) == 3
    assert int(np.linalg.matrix_rank(np.array(rows, dtype=float))) == 4
    assert generation_rank(node, 1) == 0
    assert CODING_FIELD_SIZE == 2


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"ok  {name}")
    print("all tests passed")

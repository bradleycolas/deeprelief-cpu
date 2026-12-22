"""Tests for TEED edge barrier mapping (model-free)."""

import numpy as np

from deeprelief.edges import edge_barrier


def test_edge_barrier_thresholds() -> None:
    prob = np.zeros((10, 10), dtype=np.float32)
    prob[5, 5] = 0.99  # confident contour
    prob[2, 2] = 0.50  # weak texture response
    barrier = edge_barrier(prob)
    assert barrier[5, 5] == 1.0
    assert barrier[2, 2] == 0.0
    # Dilation: a neighbour of the strong pixel is protected too.
    assert barrier[5, 6] > 0.0

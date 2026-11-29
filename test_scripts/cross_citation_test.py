"""
Tests for cross-citation counts between manuscript groups (graph.py).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from liberata_metrics.metrics.graph import get_cross_citation_count


def _references(rows, cols, data, num_manuscripts) -> sparse.csr_matrix:
    """Entry [i, j] means manuscript j cites manuscript i."""
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(num_manuscripts, num_manuscripts),
    )


class TestGetCrossCitationCount:

    def test_counts_both_directions(self):
        """B cites A once and A cites B twice. Within-group edges are excluded."""
        # 0, 1 in A; 2, 3 in B; 4 in neither.
        # col 2 -> row 0 (B cites A), col 0 -> row 2 and col 1 -> row 3 (A cites B).
        references = _references(
            [0, 2, 3, 0, 2, 0],
            [2, 0, 1, 1, 3, 4],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            5,
        )
        count = get_cross_citation_count(
            references, np.array([0, 1]), np.array([2, 3])
        )
        assert count == 3

    def test_weights_count_as_one(self):
        """A citation of weight 4 is one cross-citation, not four."""
        references = _references([0], [1], [4.0], 2)
        count = get_cross_citation_count(
            references, np.array([0]), np.array([1])
        )
        assert count == 1

    def test_duplicate_edges_count_once(self):
        """Repeated stored entries for the same citation collapse to 1."""
        references = _references([0, 0], [1, 1], [0.5, 2.5], 2)
        count = get_cross_citation_count(
            references, np.array([0]), np.array([1])
        )
        assert count == 1

    def test_explicit_zero_is_not_a_citation(self):
        references = _references([0], [1], [0.0], 2)
        count = get_cross_citation_count(
            references, np.array([0]), np.array([1])
        )
        assert count == 0

    def test_mutual_citation_counts_twice(self):
        references = _references([0, 1], [1, 0], [1.0, 1.0], 2)
        count = get_cross_citation_count(
            references, np.array([0]), np.array([1])
        )
        assert count == 2

    def test_empty_group_is_zero(self):
        references = _references([0], [1], [1.0], 2)
        assert get_cross_citation_count(
            references, np.array([], dtype=int), np.array([1])
        ) == 0

    def test_duplicate_group_indices_are_ignored(self):
        references = _references([0], [1], [1.0], 2)
        count = get_cross_citation_count(
            references, np.array([0, 0]), np.array([1, 1])
        )
        assert count == 1

    def test_input_matrix_is_unchanged(self):
        references = _references([0], [1], [4.0], 2)
        get_cross_citation_count(references, np.array([0]), np.array([1]))
        assert references[0, 1] == pytest.approx(4.0)

    def test_raises_on_dense_matrix(self):
        with pytest.raises(TypeError):
            get_cross_citation_count(np.eye(2), np.array([0]), np.array([1]))

    def test_raises_on_non_square_matrix(self):
        references = sparse.csr_matrix((2, 3))
        with pytest.raises(ValueError):
            get_cross_citation_count(references, np.array([0]), np.array([1]))

    def test_raises_on_index_out_of_range(self):
        references = _references([0], [1], [1.0], 2)
        with pytest.raises(ValueError):
            get_cross_citation_count(references, np.array([0]), np.array([2]))

import numpy as np
import pytest

from pagerank import build_transition, pagerank, pagerank_sparse


def test_cycle_gives_uniform_ranks():
    edges = [(0, 1), (1, 2), (2, 0)]
    ranks, info = pagerank(edges, n=3)
    assert np.allclose(ranks, 1.0 / 3.0, atol=1e-10)
    assert np.isclose(ranks.sum(), 1.0)
    assert info["iterations"] < 200


def test_transition_matrix_is_column_stochastic():
    edges = [(0, 1), (0, 2), (2, 0)]
    M, dangling = build_transition(3, edges)
    assert np.allclose(M.sum(axis=0)[[0, 1, 2]], [1.0, 0.0, 1.0])
    assert dangling.tolist() == [1]


def test_ranks_sum_to_one_and_are_positive():
    edges = [(0, 1), (1, 2), (2, 0), (3, 2), (4, 2), (1, 4), (4, 0)]
    ranks, _ = pagerank(edges, n=5)
    assert np.isclose(ranks.sum(), 1.0)
    assert np.all(ranks > 0)


def test_node_with_more_inbound_links_ranks_higher():
    # 3, 4, 5 all point at node 1; node 0 has a single inbound link
    edges = [(0, 1), (1, 2), (2, 0), (3, 1), (4, 1), (5, 1), (2, 4), (2, 5), (5, 0)]
    ranks, _ = pagerank(edges, n=6)
    assert ranks[1] > ranks[0]


def test_dangling_node_is_handled():
    edges = [(0, 1)]
    ranks, info = pagerank(edges, n=2)
    assert info["dangling_nodes"] == 1
    assert np.isclose(ranks.sum(), 1.0)
    assert np.all(np.isfinite(ranks))


def test_matches_direct_linear_solve_without_dangling_nodes():
    edges = [(0, 1), (1, 2), (2, 0), (2, 1), (1, 0)]
    n, d = 3, 0.85
    M, dangling = build_transition(n, edges)
    assert len(dangling) == 0
    ranks, _ = pagerank(edges, n=n, damping=d, tol=1e-14)
    direct = np.linalg.solve(np.eye(n) - d * M, np.full(n, (1.0 - d) / n))
    assert np.allclose(ranks, direct, atol=1e-9)


def test_personalization_puts_mass_near_the_seed():
    edges = [(0, 1), (1, 2), (2, 0), (3, 2), (2, 3)]
    base, _ = pagerank(edges, n=4)
    personal, _ = pagerank(edges, n=4, personalization={3: 1.0})
    assert personal[3] > base[3]


def test_sparse_matches_dense():
    rng = np.random.default_rng(0)
    n = 40
    edges = [(int(a), int(b)) for a, b in rng.integers(0, n, size=(150, 2)) if a != b]
    dense, _ = pagerank(edges, n=n, tol=1e-13)
    sp, _ = pagerank_sparse(edges, n=n, tol=1e-13)
    assert np.allclose(dense, sp, atol=1e-10)


def test_bad_damping_raises():
    with pytest.raises(ValueError):
        pagerank([(0, 1)], n=2, damping=1.5)


def test_bad_personalization_raises():
    with pytest.raises(ValueError):
        pagerank([(0, 1)], n=2, personalization={0: 0.0})

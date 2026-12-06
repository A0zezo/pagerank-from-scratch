"""PageRank by power iteration, dense and sparse, with dangling-node handling."""
from __future__ import annotations

import numpy as np

try:  # scipy is only needed for the sparse path
    from scipy import sparse as _sp
except Exception:  # pragma: no cover
    _sp = None


def build_transition(n: int, edges, weights=None):
    """Column-stochastic matrix M where M[j, i] = weight(i -> j) / out_weight(i).

    Returns (M, dangling) where `dangling` lists nodes with no out-edges.
    """
    counts = np.zeros((n, n), dtype=float)
    for k, (i, j) in enumerate(edges):
        counts[j, i] += 1.0 if weights is None else float(weights[k])
    out = counts.sum(axis=0)
    dangling = np.where(out == 0)[0]
    scale = np.where(out == 0, 1.0, out)
    return counts / scale, dangling


def _personalization(n, personalization):
    if personalization is None:
        return np.full(n, 1.0 / n)
    v = np.zeros(n, dtype=float)
    for node, w in personalization.items():
        v[node] = float(w)
    s = v.sum()
    if s <= 0:
        raise ValueError("personalization weights must sum to a positive value")
    return v / s


def pagerank(edges, n: int, damping: float = 0.85, tol: float = 1e-12,
             max_iter: int = 200, personalization=None):
    """Power iteration. Returns (ranks, info)."""
    if not 0.0 < damping < 1.0:
        raise ValueError("damping must be in (0, 1)")
    M, dangling = build_transition(n, edges)
    v = _personalization(n, personalization)
    x = v.copy()
    info = {"iterations": 0, "final_delta": None, "dangling_nodes": len(dangling)}
    for it in range(1, max_iter + 1):
        dangling_mass = x[dangling].sum() if len(dangling) else 0.0
        x_new = damping * (M @ x + dangling_mass * v) + (1.0 - damping) * v
        delta = float(np.abs(x_new - x).sum())
        x = x_new
        info["iterations"] = it
        info["final_delta"] = delta
        if delta < tol:
            break
    return x, info


def pagerank_sparse(edges, n: int, damping: float = 0.85, tol: float = 1e-12,
                    max_iter: int = 200, personalization=None):
    """Same iteration on a scipy CSR matrix, for graphs too large to densify."""
    if _sp is None:
        raise RuntimeError("scipy is required for the sparse path")
    if not 0.0 < damping < 1.0:
        raise ValueError("damping must be in (0, 1)")
    rows = np.fromiter((j for _, j in edges), dtype=np.int64, count=len(edges))
    cols = np.fromiter((i for i, _ in edges), dtype=np.int64, count=len(edges))
    data = np.ones(len(edges), dtype=float)
    M = _sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    out = np.asarray(M.sum(axis=0)).ravel()
    dangling = np.where(out == 0)[0]
    scale = np.where(out == 0, 0.0, 1.0 / np.where(out == 0, 1.0, out))
    M = M.multiply(scale[None, :]).tocsr()
    v = _personalization(n, personalization)
    x = v.copy()
    info = {"iterations": 0, "final_delta": None, "dangling_nodes": int(len(dangling))}
    for it in range(1, max_iter + 1):
        dangling_mass = x[dangling].sum() if len(dangling) else 0.0
        x_new = damping * (M @ x + dangling_mass * v) + (1.0 - damping) * v
        delta = float(np.abs(x_new - x).sum())
        x = x_new
        info["iterations"] = it
        info["final_delta"] = delta
        if delta < tol:
            break
    return x, info

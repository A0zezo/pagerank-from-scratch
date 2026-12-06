import time

import numpy as np

from pagerank import pagerank, pagerank_sparse

edges = [(0, 1), (1, 2), (2, 0), (2, 1), (3, 2), (4, 2), (1, 4), (4, 0), (5, 2), (5, 4)]
names = {0: "home", 1: "docs", 2: "blog", 3: "about", 4: "api", 5: "news"}

ranks, info = pagerank(edges, n=6)
print(f"graph: 6 nodes, {len(edges)} edges, damping 0.85")
print(f"{'node':<6} {'name':<6} {'rank':>8}")
for i in np.argsort(-ranks):
    print(f"{i:<6} {names[i]:<6} {ranks[i]:>8.4f}")
print(f"sum={ranks.sum():.6f}  iterations={info['iterations']}  final delta={info['final_delta']:.2e}")
print(f"dangling nodes: {info['dangling_nodes']}")

print("\ndamping factor")
print(f"  {'damping':>8} {'iterations':>11} {'top node':>9} {'max/min':>8}")
for d in (0.5, 0.85, 0.95, 0.99):
    r, inf = pagerank(edges, n=6, damping=d)
    print(f"  {d:>8} {inf['iterations']:>11} {names[int(np.argmax(r))]:>9} {r.max() / r.min():>8.2f}")

print("\npersonalised PageRank from 'news' (node 5)")
base, _ = pagerank(edges, n=6)
pers, _ = pagerank(edges, n=6, personalization={5: 1.0})
print(f"  {'node':<6} {'uniform':>8} {'from news':>10}")
for i in range(6):
    print(f"  {names[i]:<6} {base[i]:>8.4f} {pers[i]:>10.4f}")

dense, _ = pagerank(edges, n=6, tol=1e-14)
sparse, _ = pagerank_sparse(edges, n=6, tol=1e-14)
print(f"\nsparse vs dense on this graph: max abs diff {np.abs(dense - sparse).max():.2e}")

rng = np.random.default_rng(0)
n_big, m_big = 20000, 100000
src = rng.integers(0, n_big, size=m_big)
dst = rng.integers(0, n_big, size=m_big)
big = [(int(a), int(b)) for a, b in zip(src, dst) if a != b]
t0 = time.perf_counter()
ranks_big, info_big = pagerank_sparse(big, n=n_big, tol=1e-10, max_iter=100)
secs = time.perf_counter() - t0
print(f"\nrandom graph {n_big} nodes, {len(big)} edges: {info_big['iterations']} iterations "
      f"in {secs:.2f}s, sum={ranks_big.sum():.6f}")
top = np.argsort(-ranks_big)[:5]
print(f"top-5 nodes by rank: {top.tolist()} with ranks {np.round(ranks_big[top], 5).tolist()}")

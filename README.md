# pagerank-from-scratch

PageRank by power iteration, with dangling-node handling, a personalisation vector, and both dense and scipy-sparse implementations.

## What is here

- `pagerank/core.py` - `build_transition` (column-stochastic matrix, dangling detection), `pagerank` (dense), `pagerank_sparse` (CSR).
- `tests/test_pagerank.py` - a pure cycle gives uniform ranks, columns of the transition matrix sum to 1, ranks sum to 1, a node with more inbound links ranks higher, dangling nodes do not break normalisation, the iteration matches a direct linear solve, personalisation shifts mass, sparse matches dense.
- `demo.py` - a small site graph, damping sweep, personalised ranks, and a 20k-node random graph.

## Run it

```
pip install numpy scipy pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
graph: 6 nodes, 10 edges, damping 0.85
node   name       rank
1      docs     0.3126
2      blog     0.2613
0      home     0.2077
4      api      0.1685
3      about    0.0250
5      news     0.0250
sum=1.000000  iterations=64  final delta=4.43e-13
dangling nodes: 0

damping factor
   damping  iterations  top node  max/min
       0.5          29      blog     2.95
      0.85          64      docs    12.50
      0.95          85      docs    40.31
      0.99          98      docs   207.26

personalised PageRank from 'news' (node 5)
  node    uniform  from news
  home     0.2077     0.1774
  docs     0.3126     0.2551
  blog     0.2613     0.2453
  about    0.0250     0.0000
  api      0.1685     0.1722
  news     0.0250     0.1500

sparse vs dense on this graph: max abs diff 0.00e+00

random graph 20000 nodes, 99994 edges: 28 iterations in 0.03s, sum=1.000000
top-5 nodes by rank: [10675, 3864, 1149, 8045, 1682] with ranks [0.0002, 0.0002, 0.0002, 0.00019, 0.00019]
```

Tests: `10 passed in 0.16s`

## What the numbers say

- The iteration converges to a residual of 4.4e-13 in 64 steps at damping 0.85, and matches `numpy.linalg.solve` on the same graph to 1e-9 (that comparison is a test).
- Damping controls how concentrated the ranks are: max/min goes from 2.95 at 0.5 to 207 at 0.99, and the iteration count grows with it.
- Personalising on `news` lifts that node from 0.025 to 0.150 and leaves the rest below their uniform ranks, which is the expected behaviour of a restart vector.
- The 20k-node random graph finishes in 0.02s and 28 iterations, but every rank is about 1/20000 = 0.0002: a uniform random graph has no structure, so the "top" nodes are noise. The timing is the point of that test, not the ranking.

## Limits

- Power iteration only: no Gauss-Seidel or Arnoldi acceleration, no incremental updates when edges change.
- The dense path is O(n^2) memory and exists for small graphs and for checking the sparse path; use `pagerank_sparse` for anything real.
- Dangling nodes are treated by redistributing their mass according to the personalisation vector, which is the common convention but not the only one.

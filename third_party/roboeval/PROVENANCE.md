# Provenance

These files are copied byte for byte from the replication archive of

> Lue Fang (2026). *What can a handful of initial conditions certify? Estimands,
> few-cluster limits and valid schedules for robot policy evaluation.* Working paper,
> v1, not peer reviewed. https://doi.org/10.5281/zenodo.23632672

Archive: `roboeval-replication-archive.zip`,
SHA-256 `42af5570dabf085db256dea5fe4bf45817bd211993c10cb92228322175a2abc4`.
Public location of the archive: 〈待 Lue 填写〉 (the copy used here was the author's
local file; the hash above identifies it).
Path inside the archive: `roboeval-replication-archive/code/roboeval/`.
Licence: MIT (`LICENSE` in this directory, copied from the archive).

| File | SHA-256 |
| --- | --- |
| `certify/frontier.py` | `15eb3fa09bec4faaa2f768267197afcb62ad116b7900ec2b6f92e4c2e011f0db` |
| `certify/verify.py` | `a0fc05bbd9f836634271b6e828d58f20949d07e5edad9c7fb4ff76797094482f` |
| `certify/route_a.py` | `e8f52e737471f89523fb5876b49ca7508eb305e70e1a030f122bd7ac4b47acba` |
| `sequential/block_betting.py` | `ec526463d114a9a6519177f69455deae03b84d87bd0041f29e7ac069719ded8a` |

The three `__init__.py` files were written for this repository so that the subset
imports on its own. `tests/test_vendored.py` recomputes the hashes above.

What each file is used for here:

- `frontier.py`: the certification frontier for m clusters of r runs that all pass
  (Theorem 1), the smallest number of clusters for a claim, and the breakdown
  intraclass correlation.
- `route_a.py`: the Chernoff-Bennett lower bound from cluster counts when an upper
  bound on the intraclass correlation is assumed. It imports `verify.py`.
- `block_betting.py`: the anytime-valid test and lower confidence sequence with one
  bet per cluster (Proposition 9), used for paired comparisons of two designs.

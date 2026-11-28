"""Reruns a subset of the production realizations from their seeds and compares with the
stored raw data (Sec. IV, check (g))."""
import numpy as np
from syk_tw import TWSystem
from run_all import ledger

def dev(a, b):
    return max(abs(a[k] - b[k]) for k in a)

worst = 0.0
B = np.load('run_B.npy', allow_pickle=True)
b = [x for x in B if x[0] == 3][0]; S = TWSystem(16, 4, K=1, seed=3)
d = max(dev(ledger(S, S.protocol(beta, 3.0, b[1][i])), b[2][beta][i]) for beta in (0.0, 10.0) for i in (3, 15, 24))
print('B  seed 3        max dev', d); worst = max(worst, d)
C = np.concatenate([np.load('run_C.npy', allow_pickle=True), np.load('run_C2.npy', allow_pickle=True)])
for N, seed in ((8, 500), (12, 505), (16, 510), (20, 503)):
    c = [x for x in C if x[0] == N and x[1] == seed][0]; S = TWSystem(N, 4, K=1, seed=seed)
    d = max(dev(ledger(S, S.protocol(4.0, 3.0, mu)), c[2][mu]) for mu in (6.0, -6.0))
    print(f'C  N={N} seed={seed} max dev', d); worst = max(worst, d)
D = np.load('run_D.npy', allow_pickle=True)
for K, seed in ((1, 900), (2, 905), (3, 910)):
    x = [y for y in D if y[0] == K and y[1] == seed][0]; S = TWSystem(12, 4, K=K, seed=seed)
    d = max(dev(ledger(S, S.protocol(4.0, 3.0, x[2][i])), x[3][i]) for i in (0, 12, 20))
    print(f'D  K={K} seed={seed} max dev', d); worst = max(worst, d)
print('OVERALL max deviation rerun vs stored:', worst)

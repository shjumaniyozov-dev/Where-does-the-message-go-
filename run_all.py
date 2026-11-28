"""Production runs.  Usage: python3 run_all.py A|B|C|D"""
import sys, time, numpy as np
from multiprocessing import Pool
from syk_tw import TWSystem
ln2 = np.log(2)


def ledger(S, psi):
    g = S.groups()
    r, o, L, m, R = g['r'], g['o'], g['L'], g['m'], g['R']
    Sv = lambda X: S.entropy(psi, X)
    Sr = Sv(r)
    out = {}
    out['ro'] = Sr + Sv(o) - Sv(r + o)
    SLm, SLmr = Sv(L + m), Sv(L + m + r)
    out['rLm'] = Sr + SLm - SLmr
    out['rRo'] = Sr + SLmr - SLm            # complement identities (pure state)
    out['rL'] = Sr + Sv(L) - Sv(L + r)
    out['rm'] = Sr + Sv(m) - Sv(m + r)
    out['rR'] = Sr + Sv(R) - Sv(R + r)
    out['rLmR'] = Sr + Sv(L + m + R) - Sv(L + m + R + r)   # independent of complement trick
    out['Sr'] = Sr
    return {k: v / ln2 for k, v in out.items()}


def job_A(seed):
    N = 16
    S = TWSystem(N, 4, K=1, seed=seed)
    ts = np.arange(0, 6.01, 0.25)
    res = {}
    for beta in (0.0, 4.0):
        for mu in (6.0, -6.0, 10.0, -10.0):
            res[(beta, mu)] = [ledger(S, S.protocol(beta, t, mu)) for t in ts]
    return seed, ts, res


def job_B(seed):
    N = 16
    S = TWSystem(N, 4, K=1, seed=seed)
    mus = np.arange(-24, 24.01, 2.0)
    res = {}
    for beta in (0.0, 4.0, 10.0):
        res[beta] = [ledger(S, S.protocol(beta, 3.0, mu)) for mu in mus]
    return seed, mus, res


def job_C(args):
    N, seed = args
    S = TWSystem(N, 4, K=1, seed=seed)
    res = {}
    for mu in (6.0, -6.0):
        res[mu] = ledger(S, S.protocol(4.0, 3.0, mu))
    return N, seed, res


def job_D(args):
    K, seed = args
    S = TWSystem(12, 4, K=K, seed=seed)
    mus = np.arange(-12.0, 18.01, 1.5)
    res = [ledger(S, S.protocol(4.0, 3.0, mu)) for mu in mus]
    return K, seed, mus, res


if __name__ == '__main__':
    which = sys.argv[1]
    t0 = time.time()
    with Pool(2) as P:
        if which == 'A':
            out = P.map(job_A, range(16))
        elif which == 'B':
            out = P.map(job_B, range(16))
        elif which == 'C':
            tasks = []
            for N, ns in [(8, 64), (10, 64), (12, 48), (14, 32), (16, 24), (18, 12), (20, 6)]:
                tasks += [(N, 500 + s) for s in range(ns)]
            out = P.map(job_C, tasks, chunksize=1)
        elif which == 'D':
            tasks = [(K, 900 + s) for K in (1, 2, 3) for s in range(16)]
            out = P.map(job_D, tasks, chunksize=1)
    np.save(f'run_{which}.npy', np.array(out, dtype=object), allow_pickle=True)
    print(which, 'done', time.time() - t0)

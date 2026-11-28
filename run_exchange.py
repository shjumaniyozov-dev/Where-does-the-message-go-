"""Cluster-exchange runs (Proposition 6 and Sec. V A (iii)).

Usage: python3 run_exchange.py X      -> run_X.npy   (decoder-time scan, SYK_4 and SYK_6)
       python3 run_exchange.py check  -> prints the exact check of Proposition 6

The protocol is Eq. (7) with an output time t_out that may differ from t:
    |Psi> = S_Ro e^{-i H_R t_out} e^{i mu V} e^{-i H_L t} S_Lm e^{i H_L t} |Psi_0>.
t_out = +t is the standard protocol; t_out = -t is the time-reversed decoder.
"""
import sys, time, numpy as np
from multiprocessing import Pool
from syk_tw import TWSystem
ln2 = np.log(2)


def small_ledger(S, psi):
    g = S.groups()
    r, o, L, m, R = g['r'], g['o'], g['L'], g['m'], g['R']
    Sv = lambda X: S.entropy(psi, X)
    Sr = Sv(r)
    out = {'ro': Sr + Sv(o) - Sv(r + o)}
    SLm, SLmr = Sv(L + m), Sv(L + m + r)
    out['rLm'] = Sr + SLm - SLmr
    out['rRo'] = Sr + SLmr - SLm
    out['rR'] = Sr + Sv(R) - Sv(R + r)
    return {k: v / ln2 for k, v in out.items()}


MUS = np.concatenate([np.arange(-24, 24.01, 2.0), [8 * np.pi, -8 * np.pi]])   # N=16: +-N pi/2 appended


def job_X(args):
    q, seed = args
    N = 16
    S = TWSystem(N, q, K=1, seed=seed)
    res = {}
    for beta in (0.0, 4.0):
        for sgn in (+1, -1):
            res[(beta, sgn)] = [small_ledger(S, S.protocol(beta, 3.0, mu, t_out=sgn * 3.0)) for mu in MUS]
    return q, seed, res


def exact_check():
    """Proposition 6: at mu = +-pi N/2 the delivered information is exactly 2 bits
    for t_out = -(-1)^{q/2} t, for every beta, t and realization."""
    worst = 0.0
    for q, N in [(2, 8), (2, 12), (4, 8), (4, 12), (4, 16), (6, 12), (6, 16)]:
        for seed in (1, 2):
            S = TWSystem(N, q, K=1, seed=seed)
            g = S.groups()
            sgood = -(-1) ** (q // 2)
            for sgn_mu in (+1, -1):
                mu = sgn_mu * np.pi * N / 2
                for beta, t in [(0.0, 1.0), (4.0, 3.0), (10.0, 6.0)]:
                    good = S.mutual(S.protocol(beta, t, mu, t_out=sgood * t), g['r'], g['o']) / ln2
                    bad = S.mutual(S.protocol(beta, t, mu, t_out=-sgood * t), g['r'], g['o']) / ln2
                    worst = max(worst, abs(good - 2))
                    print(f"q={q} N={N} seed={seed} mu={sgn_mu:+d}piN/2 beta={beta:4.1f} t={t:3.1f}  "
                          f"I(r:o)[t_out={sgood:+d}t]={good:.12f}   I(r:o)[t_out={-sgood:+d}t]={bad:.6f}", flush=True)
    print("Proposition 6: max |I(r:o) - 2| =", worst)


if __name__ == '__main__':
    which = sys.argv[1]
    t0 = time.time()
    if which == 'check':
        exact_check()
    elif which == 'X':
        tasks = [(4, s) for s in range(16)] + [(6, 300 + s) for s in range(8)]
        with Pool(2) as P:
            out = P.map(job_X, tasks, chunksize=1)
        np.save('run_X.npy', np.array([out, MUS], dtype=object), allow_pickle=True)
    print(which, 'done', time.time() - t0)

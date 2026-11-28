"""Computes every number quoted in main.tex from the raw data and writes numbers.tex."""
import numpy as np
from collections import defaultdict

L = {}
def fmt(m, e=None, nd=3):
    if e is None:
        return f"{m:.{nd}f}"
    while int(round(e * 10 ** nd)) == 0 and nd < 5:   # show at least one significant error digit
        nd += 1
    return f"{m:.{nd}f}({int(round(e*10**nd))})"

A = np.load('run_A.npy', allow_pickle=True)
B = np.load('run_B.npy', allow_pickle=True)
C = np.load('run_C.npy', allow_pickle=True)
import os
if os.path.exists('run_C2.npy'):   # extra realizations at N = 18, 20 (run_C_ext.py)
    C = np.concatenate([C, np.load('run_C2.npy', allow_pickle=True)])
D = np.load('run_D.npy', allow_pickle=True)
G, tsG, musG = np.load('run_G.npy', allow_pickle=True)

# ---- ledger over all runs
dev, n, mmax, pts = 0.0, 0, 0.0, []
def acc(d, K=1):
    global dev, n, mmax
    dev = max(dev, abs(d['ro'] + d['rLmR'] - 2 * K)); n += 1
    mmax = max(mmax, abs(d['rm']))
for s in A:
    for k in s[2]:
        for d in s[2][k]: acc(d); pts.append((d['ro'], d['rLm']))
for b in B:
    for beta in b[2]:
        for d in b[2][beta]: acc(d); pts.append((d['ro'], d['rLm']))
for N, seed, res in C:
    for d in res.values(): acc(d); pts.append((d['ro'], d['rLm']))
for K, seed, mus, res in D:
    for d in res: acc(d, K)
pts = np.array(pts)
L['NLEDGER'] = str(n)

L['NPOINTS'] = str(len(pts))
L['LEDGERDEV'] = None
v = (pts[:, 0] + pts[:, 1] - 2).max()
def sci(x):
    if x == 0: return "$0$"
    ee = int(np.floor(np.log10(abs(x)))); return f"${x/10**ee:.1f}\\times10^{{{ee}}}$"
L['BOUNDVIOL'] = sci(v)
L['LEDGERDEV'] = sci(dev)
print('max |I(r:m)| over all runs', mmax)
print('closest to bound (A data, idx):', v)

# ---- run B
mus = B[0][1]
def Bstat(beta, mu, key):
    i = int(np.where(np.isclose(mus, mu))[0][0])
    a = np.array([b[2][beta][i][key] for b in B]); return a.mean(), a.std(ddof=1) / np.sqrt(len(a))
for beta, tag in ((0.0, 'zero'), (4.0, 'four'), (10.0, 'ten')):
    L[f'MUeightB{tag}P'] = fmt(*Bstat(beta, 8.0, 'ro'))
    L[f'MUeightB{tag}M'] = fmt(*Bstat(beta, -8.0, 'ro'))
L['MUeightBfourLm'] = fmt(*Bstat(4.0, 8.0, 'rLm'))
L['MUtwfourLm'] = fmt(*Bstat(4.0, 24.0, 'rLm'))
L['MUtwfourO'] = fmt(*Bstat(4.0, 24.0, 'ro'))
L['MUtwfourR'] = fmt(*Bstat(4.0, 24.0, 'rR'))
L['MUtwfourLmR'] = fmt(*Bstat(4.0, 24.0, 'rLmR'))
def Bpair(beta, mu, f):
    i = int(np.where(np.isclose(mus, mu))[0][0])
    a = np.array([f(b[2][beta][i]) for b in B]); return a.mean(), a.std(ddof=1) / np.sqrt(len(a))
L['SYNtwfour'] = fmt(*Bpair(4.0, 24.0, lambda d: d['rLmR'] - d['rLm'] - d['rR']))
L['LOSSeightBfour'] = fmt(*Bpair(4.0, 8.0, lambda d: 2 - d['rLm']))
L['CMIeightBfour'] = fmt(*Bpair(4.0, 8.0, lambda d: 2 - d['ro'] - d['rLm']))
print('mu=24 beta=4: rLmR', Bstat(4.0, 24.0, 'rLmR'), 'rL', Bstat(4.0, 24.0, 'rL'))
for beta in (0.0, 4.0, 10.0):
    print('beta', beta, 'mu=+-24 rLm', Bstat(beta, 24.0, 'rLm')[0], Bstat(beta, -24.0, 'rLm')[0])

# ---- run A traces
ts = A[0][1]
def Atr(beta, mu, key):
    a = np.array([[d[key] for d in s[2][(beta, mu)]] for s in A]); return a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))
m, e_ = Atr(4.0, 6.0, 'ro'); i = int(np.argmax(m))
L['TRpeak'] = fmt(m[i], e_[i]); L['TRtpeak'] = f"{ts[i]:.2f}"
m2, e2 = Atr(4.0, -6.0, 'ro'); j = int(np.argmax(m2[ts > 0.9]))  # exclude early direct-swap transient
L['TRpeakM'] = fmt(m2[ts > 0.9][j], e2[ts > 0.9][j])
print('mu=-6 beta=4 trace', np.round(m2, 3))
print('mu=+6 beta=4 trace', np.round(m, 3))
for beta in (0.0,):
    mm, _ = Atr(0.0, 6.0, 'ro'); print('beta0 mu6 t0', mm[0])

# ---- run C
d = defaultdict(list)
for N, seed, res in C:
    for mu in res: d[(N, mu)].append(res[mu]['ro'])
def Cs(N, mu):
    a = np.array(d[(N, mu)]); return a.mean(), a.std(ddof=1) / np.sqrt(len(a))
for N, tag in ((8, 'eight'), (16, 'sixteen'), (18, 'eighteen'), (20, 'twenty')):
    L[f'CN{tag}P'] = fmt(*Cs(N, 6.0)); L[f'CN{tag}M'] = fmt(*Cs(N, -6.0))
    L[f'CN{tag}A'] = fmt(Cs(N, 6.0)[0] - Cs(N, -6.0)[0])
def h2(p): return -(p*np.log2(p)+(1-p)*np.log2(1-p))
L['CNtwentyQtwo'] = fmt(2 - 2*h2((1+abs(np.sin(6/20)))/2))
Ns = sorted({k[0] for k in d})
for N, tag in ((18, 'eighteen'), (20, 'twenty')):
    L[f'CNreal{tag}'] = str(len(d[(N, 6.0)]))
print('realizations per N', {N: len(d[(N, 6.0)]) for N in Ns})
print('C means +', [round(Cs(N,6.)[0],3) for N in Ns], '-', [round(Cs(N,-6.)[0],3) for N in Ns])

# ---- run D
dd = defaultdict(list)
for K, seed, musD, res in D: dd[K].append([r['ro'] / K for r in res])
i6 = int(np.where(np.isclose(musD, 6.0))[0][0]); im6 = int(np.where(np.isclose(musD, -6.0))[0][0])
for K, tag in ((1, 'one'), (2, 'two'), (3, 'three')):
    a = np.array(dd[K])[:, i6]; L[f'K{tag}P'] = fmt(a.mean(), a.std(ddof=1)/np.sqrt(len(a)))
    b_ = np.array(dd[K])[:, im6]; L[f'K{tag}M'] = fmt(b_.mean(), b_.std(ddof=1)/np.sqrt(len(b_)))
    print('K', K, 'mu+6', a.mean(), 'mu-6', b_.mean())

i18 = int(np.where(np.isclose(musD, 18.0))[0][0])
a = np.array(dd[3])[:, i18]; L['KthreeEighteen'] = fmt(a.mean(), a.std(ddof=1)/np.sqrt(len(a)))
mD = np.array([np.mean(np.array(dd[K]), 0) for K in (1, 2, 3)])
for K, tag in ((1, 'one'), (2, 'two'), (3, 'three')):
    j = int(np.argmax(mD[K - 1][musD < 13])); L[f'Kpeak{tag}'] = f"{musD[musD < 13][j]:g}"
    print('K', K, 'mean I/K over mu', dict(zip(musD, np.round(mD[K - 1], 3))))
L['NmuD'] = str(len(musD))
L['DLEDGERDEV'] = sci(max(abs(r['ro'] + r['rLmR'] - 2 * K) for K, seed, mus_, res in D for r in res))

# ---- run G : time variation at beta=4
for N in (16, 64, 256):
    a = G[(N, 4.0)][:, :, 0].mean(0); print('G N', N, 'beta4 range over t', a.max() - a.min(), 'value', a.mean())
    a0 = G[(N, 0.0)][:, :, 0]; print('   beta0 max |dev| from formula', np.abs(a0 - (2-2*h2((1+abs(np.sin(0.375)))/2))).max())

# ---- run X : cluster exchange and decoder time (run_exchange.py)
if os.path.exists('run_X.npy'):
    Xout, MUS = np.load('run_X.npy', allow_pickle=True)
    def Xs(q, beta, sgn, mu, key):
        i = int(np.argmin(np.abs(MUS - mu)))
        a = np.array([res[(beta, sgn)][i][key] for qq, seed, res in Xout if qq == q])
        return a.mean(), a.std(ddof=1) / np.sqrt(len(a))
    L['XfourBadTw'] = fmt(*Xs(4, 4.0, +1, 24.0, 'ro'))
    L['XfourGoodTw'] = fmt(*Xs(4, 4.0, -1, 24.0, 'ro'))
    L['XfourGoodTwRo'] = fmt(*Xs(4, 4.0, -1, 24.0, 'rRo'))
    L['XfourGoodTwZero'] = fmt(*Xs(4, 0.0, -1, 24.0, 'ro'))
    L['XfourBadTwZero'] = fmt(*Xs(4, 0.0, +1, 24.0, 'ro'))
    L['XsixGoodTw'] = fmt(*Xs(6, 4.0, +1, 24.0, 'ro'))
    L['XsixBadTw'] = fmt(*Xs(6, 4.0, -1, 24.0, 'ro'))
    L['XfourRevSix'] = fmt(*Xs(4, 4.0, -1, 6.0, 'ro'))
    L['XsixPlusSix'] = fmt(*Xs(6, 4.0, +1, 6.0, 'ro'))
    L['XsixMinusSix'] = fmt(*Xs(6, 4.0, +1, -6.0, 'ro'))
    L['XdirectTw'] = fmt(2 - 2 * h2((1 + abs(np.sin(24 / 16))) / 2))
    # consistency: run X (q=4, t_out=+t) uses the seeds of run B and must reproduce it
    dmax = 0.0
    for qq, seed, res in Xout:
        if qq != 4: continue
        b = [bb for bb in B if bb[0] == seed][0]
        for beta in (0.0, 4.0):
            for i, mu in enumerate(MUS[:len(mus)]):
                for key in ('ro', 'rLm', 'rR'):
                    dmax = max(dmax, abs(res[(beta, +1)][i][key] - b[2][beta][i][key]))
    print('run X vs run B (same seeds, t_out=+t) max dev', dmax)
    nX = 0; vX = -1
    for qq, seed, res in Xout:
        for k in res:
            for dd_ in res[k]: nX += 1; vX = max(vX, dd_['ro'] + dd_['rLm'] - 2)
    print('run X: points', nX, 'max bound excess', vX)
    for q in (4, 6):
        for sgn in (+1, -1):
            print('X q', q, 'beta4 sgn', sgn, 'ro(mu)', np.round([Xs(q, 4.0, sgn, mu, 'ro')[0] for mu in MUS[:25]], 3))
if os.path.exists('exchange_check.log'):
    line = [l for l in open('exchange_check.log') if l.startswith('Proposition 6')][0]
    L['PROPSIXDEV'] = sci(float(line.split('=')[-1]))

# ---- E0
e0 = np.load('e0.npy'); Nn = e0[:, 0]; y = e0[:, 1]; w = 1 / e0[:, 2]
Amat = np.vstack([np.ones_like(Nn), 1/Nn, 1/Nn**2]).T
Wm = np.diag(w ** 2); cov = np.linalg.inv(Amat.T @ Wm @ Amat); c = cov @ Amat.T @ Wm @ y
chi2 = (((y - Amat @ c) * w) ** 2).sum() / (len(Nn) - 3)
err = np.sqrt(cov[0, 0] * chi2)                 # error inflated by sqrt(chi^2/dof)
L['EZERO'] = f"{c[0]:.3f}({int(round(err * 1000))})"
L['EZEROCHI'] = f"{chi2:.0f}"
L['EZEROLIN'] = f"{np.polyfit(1 / Nn, y, 1, w=w)[1]:.3f}"
print('E0 fit', c, 'err', err, 'chi2/dof', chi2)

with open('../numbers.tex', 'w') as f:
    for k, v in L.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for k, v in L.items(): print(k, v)

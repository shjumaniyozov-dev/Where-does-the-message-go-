import numpy as np, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.labelsize': 9,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2,
                     'ytick.color': INK2, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
                     'legend.fontsize': 7.5, 'legend.frameon': False, 'lines.linewidth': 1.6,
                     'figure.dpi': 200, 'savefig.bbox': 'tight', 'mathtext.fontset': 'cm'})
OUT = '../figs'
os.makedirs(OUT, exist_ok=True)


def h2(p):
    p = np.clip(p, 1e-300, 1); q = np.clip(1 - p, 1e-300, 1)
    return -(p * np.log2(p) + q * np.log2(q))


def direct_swap(mu, N):
    return 2 - 2 * h2((1 + np.abs(np.sin(mu / N))) / 2)


def style(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def load_C():
    C = np.load('run_C.npy', allow_pickle=True)
    if os.path.exists('run_C2.npy'):
        C = np.concatenate([C, np.load('run_C2.npy', allow_pickle=True)])
    return C


def mean_err(a):
    a = np.asarray(a); return a.mean(0), a.std(0, ddof=1) / np.sqrt(a.shape[0])


# ------------------------------------------------------------------ Fig 1: protocol
def fig_protocol():
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.set_xlim(0, 12.3); ax.set_ylim(-0.6, 4.6); ax.axis('off')
    rows = {'r': 4, 'm': 3, 'L': 2, 'R': 1, 'o': 0}
    for k, y in rows.items():
        ax.plot([0.6, 10.8], [y, y], color=INK2, lw=0.9)
        ax.text(0.4, y, {'r': r'$r$', 'm': r'$m$', 'L': r'$L$', 'R': r'$R$', 'o': r'$o$'}[k],
                ha='right', va='center', fontsize=9)
    def box(x, y0, y1, txt, c, w=1.36, fs=7.6):
        ax.add_patch(plt.Rectangle((x - w / 2, y0 - 0.34), w, y1 - y0 + 0.64, fc='white', ec=c, lw=1.2, zorder=3))
        ax.text(x, (y0 + y1) / 2, txt, ha='center', va='center', fontsize=fs, zorder=4)
    ax.plot([0.9, 0.9], [3, 4], color=INK, lw=1.0); ax.plot(0.9, 3, 'o', ms=3, color=INK); ax.plot(0.9, 4, 'o', ms=3, color=INK)
    ax.text(0.95, 4.35, 'Bell', fontsize=7.5, ha='center')
    ax.plot([0.9, 0.9], [1, 2], color=INK, lw=1.0, ls=':'); ax.text(0.95, 1.5, ' TFD', fontsize=7.5, va='center')
    box(2.3, 2, 2, r'$e^{iH_Lt}$', C1, fs=6.6)
    box(3.75, 2, 3, r'$S_{Lm}$', C2)
    box(5.2, 2, 2, r'$e^{-iH_Lt}$', C1, fs=6.6)
    box(6.6, 1, 2, r'$e^{i\mu V}$', C3)
    box(8.25, 1, 1, r'$e^{-iH_Rt_{\rm out}}$', C1, w=1.75, fs=6.3)
    box(9.9, 0, 1, r'$S_{Ro}$', C2)
    ax.text(10.95, 4.0, r'$I(r{:}o)$ ?', fontsize=8, va='center')
    ax.text(10.95, 2.5, r'$I(r{:}Lm)$ ?', fontsize=8, va='center')
    fig.savefig(f'{OUT}/fig1_protocol.pdf'); plt.close(fig)


# ------------------------------------------------------------------ Fig 2: mu scan
def fig_muscan():
    B = np.load('run_B.npy', allow_pickle=True)
    mus = B[0][1]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    for ax, beta in zip(axs, (0.0, 4.0, 10.0)):
        for key, c, mk, lab in (('ro', C1, 'o', r'$I(r{:}o)$ delivered'),
                                ('rLm', C2, 's', r'$I(r{:}Lm)$ left at source'),
                                ('rR', C3, '^', r'$I(r{:}R)$ in receiving cluster')):
            a = np.array([[d[key] for d in b[2][beta]] for b in B])
            m, e = mean_err(a)
            ax.errorbar(mus, m, yerr=e, color=c, marker=mk, ms=3.2, lw=1.3, capsize=0, label=lab)
        ax.axvline(0, color=INK2, lw=0.5)
        ax.set_title(rf'$\beta J={beta:g}$', fontsize=9)
        ax.set_xlabel(r'coupling $\mu$'); style(ax)
    axs[0].set_ylabel('mutual information (bits)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    axs[0].set_ylim(-0.05, 2.1)
    fig.savefig(f'{OUT}/fig2_muscan.pdf'); plt.close(fig)


# ------------------------------------------------------------------ Fig 3: time traces
def fig_traces():
    A = np.load('run_A.npy', allow_pickle=True)
    ts = A[0][1]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.0), sharex=True, sharey=True)
    for i, beta in enumerate((0.0, 4.0)):
        for j, mu in enumerate((6.0, -6.0)):
            ax = axs[i, j]
            for key, c, ls, lab in (('ro', C1, '-', r'$I(r{:}o)$'), ('rLm', C2, '--', r'$I(r{:}Lm)$'),
                                    ('rR', C3, '-.', r'$I(r{:}R)$'), ('rL', C4, ':', r'$I(r{:}L)$')):
                a = np.array([[d[key] for d in s[2][(beta, mu)]] for s in A])
                m, e = mean_err(a)
                ax.plot(ts, m, color=c, ls=ls, label=lab)
                ax.fill_between(ts, m - e, m + e, color=c, alpha=0.18, lw=0)
            a = np.array([[2 - d['ro'] for d in s[2][(beta, mu)]] for s in A])
            ax.plot(ts, a.mean(0), color=INK2, lw=0.8, label=r'bound $2-I(r{:}o)$')
            ax.set_title(rf'$\beta J={beta:g},\ \mu={mu:+g}$', fontsize=9); style(ax)
    for ax in axs[1]: ax.set_xlabel(r'time $t$ (units of $J^{-1}$)')
    for ax in axs[:, 0]: ax.set_ylabel('bits')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(f'{OUT}/fig3_traces.pdf'); plt.close(fig)


# ------------------------------------------------------------------ Fig 4: bound scatter
def fig_bound():
    pts = []
    B = np.load('run_B.npy', allow_pickle=True)
    for b in B:
        for beta in b[2]:
            pts += [(d['ro'], d['rLm'], d['rR']) for d in b[2][beta]]
    C = load_C()
    for N, seed, res in C:
        pts += [(d['ro'], d['rLm'], d['rR']) for d in res.values()]
    if os.path.exists('run_A.npy'):
        A = np.load('run_A.npy', allow_pickle=True)
        for s in A:
            for k in s[2]:
                pts += [(d['ro'], d['rLm'], d['rR']) for d in s[2][k]]
    pts = np.array(pts)
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('blues_trunc', plt.get_cmap('Blues')(np.linspace(0.25, 1.0, 256)))
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.clip(pts[:, 2], 0, None), s=3, cmap=cm, vmin=0.0, vmax=1.6, lw=0, rasterized=True)
    x = np.linspace(0, 2, 50)
    ax.plot(x, 2 - x, color=INK, lw=1.0, label=r'$I(r{:}Lm)=2-I(r{:}o)$')
    ax.fill_between(x, 2 - x, 2.1, color='#f47230', alpha=0.12, lw=0, label='forbidden, Eq. (9)')
    ax.set_xlim(0, 2); ax.set_ylim(0, 2.1)
    ax.set_xlabel(r'delivered $I(r{:}o)$ (bits)'); ax.set_ylabel(r'left at source $I(r{:}Lm)$ (bits)')
    cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label(r'$I(r{:}R)$ (bits)', fontsize=8)
    ax.legend(loc='upper right'); style(ax)
    viol = np.max(pts[:, 1] + pts[:, 0] - 2)
    fig.savefig(f'{OUT}/fig4_bound.pdf'); plt.close(fig)
    return len(pts), viol


# ------------------------------------------------------------------ Fig 5: finite size
def fig_finiteN():
    C = load_C()
    d = defaultdict(list)
    for N, seed, res in C:
        for mu in res: d[(N, mu)].append(res[mu]['ro'])
    Ns = sorted({k[0] for k in d})
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    out = {}
    for mu, c, mk in ((6.0, C1, 'o'), (-6.0, C2, 's')):
        m = [np.mean(d[(N, mu)]) for N in Ns]; e = [np.std(d[(N, mu)], ddof=1) / np.sqrt(len(d[(N, mu)])) for N in Ns]
        ax.errorbar(Ns, m, yerr=e, color=c, marker=mk, ms=3.5, label=rf'SYK$_4$, $\mu={mu:+g}$')
        out[mu] = (m, e)
    Nf = np.linspace(8, 20, 100)
    ax.plot(Nf, direct_swap(6.0, Nf), color=C3, ls='--', label=r'SYK$_2$, $\mu=6$, $\beta=0$ (exact, Prop. 5)')
    ax.set_xlabel(r'$N$ (Majoranas per side)'); ax.set_ylabel(r'$I(r{:}o)$ (bits)')
    ax.set_title(r'SYK$_4$: $\beta J=4,\ t=3$', fontsize=9)
    ax.set_ylim(0, 0.78); ax.legend(loc='upper right', ncol=1); style(ax)
    fig.savefig(f'{OUT}/fig5_finiteN.pdf'); plt.close(fig)
    return Ns, out


# ------------------------------------------------------------------ Fig 6: message size K
def fig_K():
    D = np.load('run_D.npy', allow_pickle=True)
    d = defaultdict(list)
    for K, seed, mus, res in D:
        d[K].append([[r['ro'] / K, r['rLm'] / K] for r in res])
    mus = D[0][2]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    out = {}
    for K, c, mk in ((1, C1, 'o'), (2, C2, 's'), (3, C3, '^')):
        a = np.array(d[K])[:, :, 0]; m, e = mean_err(a)
        ax.errorbar(mus, m, yerr=e, color=c, marker=mk, ms=2.8, lw=1.3, label=rf'$K={K}$')
        out[K] = (m, e)
    ax.set_xlabel(r'coupling $\mu$'); ax.set_ylabel(r'$I(r{:}o)/K$ (bits per mode)')
    ax.set_title(r'$N=12,\ \beta J=4,\ t=3$', fontsize=9)
    ax.legend(loc='upper left'); style(ax)
    fig.savefig(f'{OUT}/fig6_K.pdf'); plt.close(fig)
    return mus, out


# ------------------------------------------------------------------ Fig 7: q=2 vs q=4
def fig_q2():
    G, ts, mus = np.load('run_G.npy', allow_pickle=True)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ax = axs[0]
    for (N, c, ls) in ((16, C2, '--'), (64, C3, '-.'), (256, C4, ':')):
        a = G[(N, 4.0)][:, :, 0]
        ax.plot(ts, a.mean(0), color=c, ls=ls, label=rf'SYK$_2$, $N={N}$, $\mu/N=0.375$')
    if os.path.exists('run_A.npy'):
        A = np.load('run_A.npy', allow_pickle=True)
        a = np.array([[d['ro'] for d in s[2][(4.0, 6.0)]] for s in A]); m, e = mean_err(a)
        ax.plot(A[0][1], m, color=C1, label=r'SYK$_4$, $N=16$, $\mu=6$')
        ax.fill_between(A[0][1], m - e, m + e, color=C1, alpha=0.18, lw=0)
    ax.axhline(direct_swap(6.0, 16), color=INK2, lw=0.6)
    ax.set_xlabel(r'time $t$'); ax.set_ylabel(r'$I(r{:}o)$ (bits)'); ax.set_title(r'$\beta J=4$', fontsize=9)
    ax.set_ylim(0.15, 0.80); ax.legend(loc='upper left', fontsize=6.2); style(ax)
    ax = axs[1]
    B = np.load('run_B.npy', allow_pickle=True)
    a = np.array([[d['ro'] for d in b[2][4.0]] for b in B]); m, e = mean_err(a)
    ax.errorbar(B[0][1], m, yerr=e, color=C1, marker='o', ms=3, label=r'SYK$_4$, $t_{\rm out}=+t$')
    if os.path.exists('run_X.npy'):
        Xout, MUS = np.load('run_X.npy', allow_pickle=True)
        order = np.argsort(MUS)
        for q, sgn, c, mk, lab in ((4, -1, C4, 'D', r'SYK$_4$, $t_{\rm out}=-t$'),
                                   (6, +1, C3, 'v', r'SYK$_6$, $t_{\rm out}=+t$')):
            a = np.array([[res[(4.0, sgn)][i]['ro'] for i in order] for qq, seed, res in Xout if qq == q])
            m3, e3 = mean_err(a)
            ax.errorbar(MUS[order], m3, yerr=e3, color=c, marker=mk, ms=2.8, lw=1.1, label=lab)
    a = G[('scan', 4.0)][:, :, 0]; m2, e2 = mean_err(a)
    ax.errorbar(mus, m2, yerr=e2, color=C2, marker='s', ms=3, label=r'SYK$_2$, $t_{\rm out}=+t$')
    mf = np.linspace(-24, 24, 400)
    ax.plot(mf, direct_swap(mf, 16), color=INK2, lw=0.8, ls='--', label='direct swap, Prop. 4')
    for xv in (-8 * np.pi, 8 * np.pi): ax.axvline(xv, color=INK2, lw=0.5, ls=':')
    ax.set_xlabel(r'coupling $\mu$'); ax.set_title(r'$N=16,\ \beta J=4,\ t=3$', fontsize=9)
    ax.set_ylabel(r'$I(r{:}o)$ (bits)')
    ax.legend(loc='upper center', fontsize=6.0, ncol=2); ax.set_ylim(-0.05, 3.0); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0]); style(ax)
    fig.savefig(f'{OUT}/fig7_q2.pdf'); plt.close(fig)


if __name__ == '__main__':
    fig_protocol(); fig_muscan(); print('bound', fig_bound()); print(fig_finiteN()); print(fig_K()); fig_q2()
    if os.path.exists('run_A.npy'): fig_traces()

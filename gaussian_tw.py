"""
Independent covariance-matrix (fermionic Gaussian) implementation of the same
protocol for the quadratic q=2 SYK model.  Used (i) to cross-check the
exact-diagonalization code to machine precision and (ii) to reach large N.

Gamma_ab = (i/2) <[chi_a, chi_b]>.   A Gaussian unitary U = exp(chi^T A chi / 4)
(A real antisymmetric) acts as Gamma -> e^A Gamma e^{A^T}.
"""
import numpy as np
from scipy.linalg import expm, schur
from syk_tw import syk_couplings


def tfd_pair_cov(eps, beta):
    """4x4 covariance of the TFD of one normal-mode pair with
    H_L = (eps/2) i eta_L1 eta_L2, built by a 2-qubit ED that is independent
    of the main ED code.  Order: (eta_L1, eta_L2, eta_R1, eta_R2)."""
    X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1.]); I2 = np.eye(2)
    g = [np.kron(X, I2), np.kron(Y, I2), np.kron(Z, X), np.kron(Z, Y)]
    # |I>: (eta_Lj + i eta_Rj)|I> = 0  ->  ground state of sum_j (1 + i eta_Lj eta_Rj)
    P = sum(np.eye(4) + 1j * g[j] @ g[j + 2] for j in range(2))
    w, v = np.linalg.eigh((P + P.conj().T) / 2)
    I = v[:, 0]
    assert w[0] < 1e-12 and w[1] > 0.5
    HL = (eps / 2) * 1j * g[0] @ g[1]
    wl, vl = np.linalg.eigh(HL)
    psi = (vl * np.exp(-beta * wl / 2)) @ vl.conj().T @ I
    psi /= np.linalg.norm(psi)
    G = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            if a != b:
                G[a, b] = np.real(np.vdot(psi, 1j * g[a] @ g[b] @ psi))
    return G


def entropy_from_cov(G):
    ev = np.sort(np.linalg.eigvalsh(1j * G))
    M = len(ev) // 2
    nu = np.clip(ev[M:], 0, 1)          # one of each +-nu pair
    p = (1 + nu) / 2
    s = 0.0
    for x in (p, 1 - p):
        x = x[x > 1e-15]
        s -= (x * np.log(x)).sum()
    return float(s)


class GaussTW:
    def __init__(self, N, K=1, J=1.0, seed=0):
        self.N, self.K = N, K
        rng = np.random.default_rng(seed)
        combs, Js = syk_couplings(N, 2, J, rng)          # same couplings as ED
        h = np.zeros((N, N))
        for (a, b), j in zip(combs, Js):
            h[a, b] = j; h[b, a] = -j
        self.h = h
        # index layout: L 0..N-1 | E: m(2K) r(2K) o(2K) | R
        self.iL = np.arange(N)
        self.iE = N + np.arange(6 * K)
        self.iR = N + 6 * K + np.arange(N)
        self.D = 2 * N + 6 * K

    def maj_index(self, block, j):
        return {'L': self.iL, 'E': self.iE, 'R': self.iR}[block][j]

    def initial(self, beta):
        N, K = self.N, self.K
        T, Q = schur(self.h, output='real')          # h = Q T Q^T
        G = np.zeros((self.D, self.D))
        # normal modes eta = Q^T chi  (chi = Q eta)
        GLL = np.zeros((N, N)); GLR = np.zeros((N, N)); GRR = np.zeros((N, N))
        for k in range(N // 2):
            eps = T[2 * k, 2 * k + 1]
            g4 = tfd_pair_cov(eps, beta)
            s = slice(2 * k, 2 * k + 2)
            GLL[s, s] = g4[:2, :2]; GLR[s, s] = g4[:2, 2:]; GRR[s, s] = g4[2:, 2:]
        iL, iR = self.iL, self.iR
        G[np.ix_(iL, iL)] = Q @ GLL @ Q.T
        G[np.ix_(iL, iR)] = Q @ GLR @ Q.T
        G[np.ix_(iR, iL)] = -(Q @ GLR @ Q.T).T
        G[np.ix_(iR, iR)] = Q @ GRR @ Q.T
        for k in range(K):
            for a in range(2):
                m = self.maj_index('E', 2 * k + a); r = self.maj_index('E', 2 * (K + k) + a)
                G[m, r] = -1.0; G[r, m] = 1.0           # <i m r> = -1
            o1 = self.maj_index('E', 2 * (2 * K + k)); o2 = o1 + 1
            G[o1, o2] = -1.0; G[o2, o1] = 1.0           # <i o1 o2> = -1
        return G

    def apply(self, G, A):
        R = expm(A)
        return R @ G @ R.T

    def evolve(self, G, side, t):
        A = np.zeros((self.D, self.D))
        if side == 'L':
            A[np.ix_(self.iL, self.iL)] = t * self.h
        else:                                   # H_R = -H[J](chi_R)
            A[np.ix_(self.iR, self.iR)] = -t * self.h
        return self.apply(G, A)

    def fswap(self, G, a, b):
        A = np.zeros((self.D, self.D)); A[b, a] = np.pi / 2; A[a, b] = -np.pi / 2
        return self.apply(G, A)

    def couple(self, G, mu):
        A = np.zeros((self.D, self.D))
        for j in range(self.N):
            A[self.iL[j], self.iR[j]] = -mu / self.N
            A[self.iR[j], self.iL[j]] = mu / self.N
        return self.apply(G, A)

    def protocol(self, beta, t, mu, t_out=None):
        t_out = t if t_out is None else t_out
        K = self.K
        G = self.initial(beta)
        G = self.evolve(G, 'L', -t)
        for k in range(K):
            for a in range(2):
                G = self.fswap(G, self.maj_index('L', 2 * k + a), self.maj_index('E', 2 * k + a))
        G = self.evolve(G, 'L', t)
        G = self.couple(G, mu)
        G = self.evolve(G, 'R', t_out)
        for k in range(K):
            for a in range(2):
                G = self.fswap(G, self.maj_index('R', 2 * k + a), self.maj_index('E', 2 * (2 * K + k) + a))
        return G

    def groups(self):
        N, K = self.N, self.K
        E = self.iE
        return dict(L=list(self.iL), m=list(E[:2 * K]), r=list(E[2 * K:4 * K]),
                    o=list(E[4 * K:]), R=list(self.iR))

    def S(self, G, idx):
        idx = list(idx)
        return entropy_from_cov(G[np.ix_(idx, idx)])

    def mutual(self, G, A, B):
        return self.S(G, A) + self.S(G, B) - self.S(G, A + B)

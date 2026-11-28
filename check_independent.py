"""Fully independent verification (dense matrices, no code shared with syk_tw.py).

Jordan-Wigner order [r, o, m, L(N/2 modes), R(N/2 modes)], so that {r}, {r,o}, {r,o,m}
are prefixes and their fermionic reduced states are ordinary qubit partial traces.
Checks:
  1. U chi_L U^+ = chi_R and U chi_R U^+ = -chi_L for U = e^{i mu V} at mu = pi N/2.
  2. Proposition 6 (cluster exchange) for q = 2, 4, 6.
  3. Agreement of I(r:o) with syk_tw.py for sample parameters (same couplings).
"""
import numpy as np
from itertools import combinations
from math import factorial
from scipy.linalg import expm, eigh
import scipy.sparse as sp

X = sp.csr_matrix(np.array([[0, 1], [1, 0]], complex)); Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]]))
Z = sp.csr_matrix(np.diag([1., -1.]).astype(complex)); I2 = sp.identity(2, dtype=complex, format='csr')


def majoranas(nq):
    out = []
    for k in range(nq):
        for P in (X, Y):
            ops = [Z] * k + [P] + [I2] * (nq - k - 1)
            M = ops[0]
            for o in ops[1:]:
                M = sp.kron(M, o, format='csr')
            out.append(M)
    return out


def vn(rho):
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2); w = w[w > 1e-14]
    return float(-(w * np.log2(w)).sum())


def prefix_rho(psi, k, nq):
    A = psi.reshape(2 ** k, 2 ** (nq - k)); return A @ A.conj().T


class Dense:
    def __init__(self, N, q, Js_combs):
        self.N, self.n = N, N // 2
        self.nq = 3 + N
        ch = majoranas(self.nq)
        self.r, self.o, self.m = ch[0:2], ch[2:4], ch[4:6]
        self.L = ch[6:6 + N]; self.R = ch[6 + N:6 + 2 * N]
        combs, Js = Js_combs
        def H(chi):
            Hm = sp.csr_matrix((2 ** self.nq, 2 ** self.nq), dtype=complex)
            for c, J in zip(combs, Js):
                P = chi[c[0]]
                for a in c[1:]: P = P @ chi[a]
                Hm = Hm + (1j) ** (q // 2) * 2 ** (-q / 2) * J * P
            return Hm.toarray()
        self.HL = H(self.L)
        HR0 = H(self.R)
        d = 2 ** self.nq
        # infinite-T TFD and register states as a joint projector on a random vector
        v = np.random.default_rng(5).normal(size=d).astype(complex)
        # (chi_L - i chi_R)|I> = 0  <=>  i chi_L chi_R = +1
        for j in range(N):
            v = (v + 1j * (self.L[j] @ (self.R[j] @ v))) / 2
        for P in [self.m[a] @ self.r[a] for a in range(2)] + [self.o[0] @ self.o[1]]:
            v = (v - 1j * (P @ v)) / 2                                        # <i m r> = -1, o empty
        self.I = v / np.linalg.norm(v)
        errs = {s: np.linalg.norm((self.HL - s * HR0) @ self.I) for s in (1, -1)}
        self.s = min(errs, key=errs.get); self.tfd_err = errs[self.s]
        self.HR = self.s * HR0
        self.wL, self.vL = eigh(self.HL); self.wR, self.vR = eigh(self.HR)
        self.V = (sum(1j * self.L[j] @ self.R[j] for j in range(N)) / (2 * N)).toarray()
        self.wV, self.vV = eigh(self.V)
        Id = sp.identity(d, dtype=complex, format='csr')
        self.SLm = Id; self.SRo = Id
        for a in range(2):
            self.SLm = self.SLm @ (Id + self.m[a] @ self.L[a]) / np.sqrt(2)
            self.SRo = self.SRo @ (Id + self.o[a] @ self.R[a]) / np.sqrt(2)

    @staticmethod
    def ev(w, v, f, psi):
        return v @ (f(w) * (v.conj().T @ psi))

    def protocol(self, beta, t, mu, tout):
        wL, vL, wR, vR = self.wL, self.vL, self.wR, self.vR
        psi = self.ev(wL, vL, lambda w: np.exp(-beta * (w - w.min()) / 2), self.I)
        psi /= np.linalg.norm(psi)
        psi = self.ev(wL, vL, lambda w: np.exp(1j * w * t), psi)
        psi = self.SLm @ psi
        psi = self.ev(wL, vL, lambda w: np.exp(-1j * w * t), psi)
        psi = self.ev(self.wV, self.vV, lambda w: np.exp(1j * mu * w), psi)
        psi = self.ev(wR, vR, lambda w: np.exp(-1j * w * tout), psi)
        return self.SRo @ psi

    def I_ro(self, psi):
        Sr = vn(prefix_rho(psi, 1, self.nq)); Sro = vn(prefix_rho(psi, 2, self.nq))
        rho = prefix_rho(psi, 2, self.nq).reshape(2, 2, 2, 2)
        So = vn(np.einsum('abac->bc', rho))     # qubit o after tracing qubit r (no string: r precedes o)
        return Sr + So - Sro


if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from syk_tw import TWSystem, syk_couplings
    worst6 = worstU = worstED = 0.0
    for q, N in [(2, 8), (4, 8), (6, 8)]:
        for seed in (1, 2):
            rng = np.random.default_rng(seed)
            cj = syk_couplings(N, q, 1.0, rng)
            D = Dense(N, q, cj)
            Uex = (D.vV * np.exp(1j * (np.pi * N / 2) * D.wV)) @ D.vV.conj().T
            for j in range(N):
                worstU = max(worstU, np.abs(Uex @ (D.L[j] @ Uex.conj().T) - D.R[j].toarray()).max(),
                             np.abs(Uex @ (D.R[j] @ Uex.conj().T) + D.L[j].toarray()).max())
            s = D.s
            for beta, t in [(0.0, 1.0), (4.0, 3.0), (10.0, 6.0)]:
                good = D.I_ro(D.protocol(beta, t, np.pi * N / 2, -s * t))
                worst6 = max(worst6, abs(good - 2))
            E = TWSystem(N, q, K=1, seed=seed); g = E.groups()
            for beta, t, mu, tout in [(4.0, 3.0, 6.0, 3.0), (4.0, 3.0, -6.0, 3.0), (0.0, 2.0, 10.0, -2.0), (10.0, 1.5, 3.0, 1.5)]:
                a = D.I_ro(D.protocol(beta, t, mu, tout))
                b = E.mutual(E.protocol(beta, t, mu, t_out=tout), g['r'], g['o']) / np.log(2)
                worstED = max(worstED, abs(a - b))
                print(f"q={q} N={N} seed={seed} beta={beta} t={t} mu={mu} tout={tout}: dense {a:.12f}  ED {b:.12f}")
            print(f"q={q} N={N} seed={seed}: H_R sign {s:+d} (TFD residual {D.tfd_err:.1e})", flush=True)
    print("max |U chi U^+ - expected|      =", worstU)
    print("Proposition 6, dense: max |I-2| =", worst6)
    print("dense vs syk_tw ED, max |dI|    =", worstED)

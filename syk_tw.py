"""
Exact-diagonalization simulation of the Gao-Jafferis traversable-wormhole
teleportation protocol in two copies of the Majorana SYK model, with full
fermionic bookkeeping of where the quantum information of the message goes.

Conventions
-----------
* Majoranas chi_a, chi_a^2 = 1, {chi_a, chi_b} = 2 delta_ab.
* SYK_q:  H = i^{q/2} sum_{a1<..<aq} J_{a1..aq} psi_a1 ... psi_aq,  psi = chi/sqrt2,
          <J^2> = (q-1)! J^2 / N^{q-1}   (Maldacena-Stanford convention).
* Global Jordan-Wigner order of fermionic modes (= qubits):
          [ L (N/2 modes) | E = (m_1..m_K, r_1..r_K, o_1..o_K) | R (N/2 modes) ]
  m = message register, r = reference, o = output.
* Coupling  V = (1/(2N)) sum_j i chi_L^j chi_R^j.
* TFD: |I> defined by (chi_L^j - i chi_R^j)|I> = 0, i.e. <i chi_L^j chi_R^j> = +1 ;
  |TFD> ~ exp(-beta H_L/2)|I>.  The registers are inserted with the proper fermionic
  tensor-product sign (-1)^{n_E n_R} (JW order L, E, R), so this condition holds for the
  global Majoranas.

A Pauli-string operator O on a block of n qubits is stored as (mask, c) with
(O psi)[i] = c[i] psi[i ^ mask].
"""
import numpy as np
from itertools import combinations
from math import factorial

# ---------------------------------------------------------------- block ops
def popcount(x):
    x = np.asarray(x, dtype=np.int64)
    c = np.zeros_like(x)
    while np.any(x):
        c += x & 1
        x = x >> 1
    return c


def block_majoranas(n):
    """2n Majoranas on n qubits (qubit 0 = most significant bit)."""
    dim = 2 ** n
    idx = np.arange(dim)
    ops = []
    for k in range(n):
        bitpos = n - 1 - k
        mask = 1 << bitpos
        # Z string on qubits 0..k-1 = bits n-1 .. n-k
        if k > 0:
            hi = idx >> (n - k)
            zs = (-1.0) ** popcount(hi)
        else:
            zs = np.ones(dim)
        b = (idx >> bitpos) & 1
        # X_k :  O|j> = zs_j |j^mask>  ->  (O psi)[i] = zs_{i^mask} psi[i^mask]
        cX = zs[idx ^ mask].astype(complex)
        # Y_k :  Y|0> = i|1>, Y|1> = -i|0>  ->  c_j = zs_j * i*(-1)^{b_j}
        cj = zs * 1j * (-1.0) ** b
        cY = cj[idx ^ mask]
        ops.append((mask, cX))
        ops.append((mask, cY))
    return ops


def op_mul(o1, o2):
    """product O1 O2"""
    m1, c1 = o1
    m2, c2 = o2
    idx = np.arange(len(c1))
    return (m1 ^ m2, c1 * c2[idx ^ m1])


def op_dense(o):
    m, c = o
    d = len(c)
    M = np.zeros((d, d), complex)
    i = np.arange(d)
    M[i, i ^ m] = c
    return M


def parity_diag(n):
    return (-1.0) ** popcount(np.arange(2 ** n))


# ---------------------------------------------------------------- SYK
def syk_couplings(N, q, J=1.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    combs = list(combinations(range(N), q))
    sigma = np.sqrt(factorial(q - 1) * J ** 2 / N ** (q - 1))
    return combs, rng.normal(0.0, sigma, size=len(combs))


def syk_hamiltonian(majs, combs, Js, q):
    """H = i^{q/2} sum J psi..psi,  psi = chi/sqrt2 ; dense Hermitian matrix"""
    d = len(majs[0][1])
    H = np.zeros((d, d), complex)
    i = np.arange(d)
    pref = (1j) ** (q // 2) * 2.0 ** (-q / 2)
    for comb, J in zip(combs, Js):
        o = majs[comb[0]]
        for a in comb[1:]:
            o = op_mul(o, majs[a])
        m, c = o
        H[i, i ^ m] += pref * J * c
    return H


# ---------------------------------------------------------------- system
class TWSystem:
    def __init__(self, N, q, K=1, J=1.0, seed=0, HR_sign=None):
        assert N % 2 == 0
        self.N, self.q, self.K = N, q, K
        self.n = N // 2
        self.nE = 3 * K
        self.dL = self.dR = 2 ** self.n
        self.dE = 2 ** self.nE
        self.mL = block_majoranas(self.n)          # chi_L^j
        self.mR = block_majoranas(self.n)          # chi_R^j (local part)
        self.mE = block_majoranas(self.nE)
        self.PL = parity_diag(self.n)
        self.PE = parity_diag(self.nE)
        rng = np.random.default_rng(seed)
        combs, Js = syk_couplings(N, q, J, rng)
        self.HL = syk_hamiltonian(self.mL, combs, Js, q)
        HR0 = syk_hamiltonian(self.mR, combs, Js, q)
        self.I = self._infinite_T_state()
        # choose H_R = s * H[J](chi_R) such that (H_L - H_R)|I> = 0
        if HR_sign is None:
            errs = {}
            for s in (+1, -1):
                v = self.apply_block(self.I, 0, self.HL) - s * self.apply_block(self.I, 2, HR0)
                errs[s] = np.linalg.norm(v)
            s = min(errs, key=errs.get)
            self.HR_sign, self.tfd_err = s, errs[s]
        else:
            self.HR_sign = HR_sign
        self.HR = self.HR_sign * HR0
        self.EL, self.VL = np.linalg.eigh(self.HL)
        self.ER, self.VR = np.linalg.eigh(self.HR)

    # ---- elementary actions on psi[L,E,R]
    @staticmethod
    def apply_block(psi, axis, M):
        return np.moveaxis(np.tensordot(M, psi, axes=([1], [axis])), 0, axis)

    @staticmethod
    def apply_pauli(psi, axis, o):
        m, c = o
        d = len(c)
        idx = np.arange(d) ^ m
        sh = [1, 1, 1]
        sh[axis] = d
        return c.reshape(sh) * np.take(psi, idx, axis=axis)

    def _diag(self, psi, axis, diag):
        sh = [1, 1, 1]
        sh[axis] = len(diag)
        return psi * diag.reshape(sh)

    def maj(self, psi, block, j):
        """apply global Majorana  (block in 'L','E','R', local index j)"""
        if block == 'L':
            return self.apply_pauli(psi, 0, self.mL[j])
        if block == 'E':
            psi = self._diag(psi, 0, self.PL)
            return self.apply_pauli(psi, 1, self.mE[j])
        if block == 'R':
            psi = self._diag(psi, 0, self.PL)
            psi = self._diag(psi, 1, self.PE)
            return self.apply_pauli(psi, 2, self.mR[j])
        raise ValueError

    # ---- states
    def _infinite_T_state(self):
        rng = np.random.default_rng(12345)
        psi = rng.normal(size=(self.dL, 1, self.dR)) + 1j * rng.normal(size=(self.dL, 1, self.dR))
        # use a temporary E dimension 1 : R Majorana strings then only P_L
        for j in range(self.N):
            # (chi_L - i chi_R)|I> = 0  <=>  i chi_L chi_R |I> = +|I>  ->  project with (1 + i chi_L chi_R)/2
            t = self.apply_pauli(self._diag(psi, 0, self.PL), 2, self.mR[j])
            t = self.apply_pauli(t, 0, self.mL[j])
            psi = 0.5 * (psi + 1j * t)
        psi /= np.linalg.norm(psi)
        return psi[:, 0, :][:, None, :]

    def tfd(self, beta):
        w = np.exp(-beta * (self.EL - self.EL.min()) / 2.0)
        M = (self.VL * w) @ self.VL.conj().T
        psi = self.apply_block(self.I, 0, M)
        return psi / np.linalg.norm(psi)

    def initial_state(self, beta):
        """|TFD>_{LR} (x) Bell(r_k,m_k) (x) |0>_o"""
        tfd = self.tfd(beta)[:, 0, :]
        K = self.K
        # E block: build Bell pairs as joint eigenstate of i m_k^a r_k^a = -1 (a=1,2)
        e = np.zeros(self.dE, complex); e[0] = 1.0
        psiE = np.ones(self.dE, complex) / np.sqrt(self.dE)
        psiE = np.random.default_rng(7).normal(size=self.dE) + 0j
        for k in range(K):
            for a in range(2):
                mk = self.mE[2 * k + a]
                rk = self.mE[2 * (K + k) + a]
                o = op_mul(mk, rk)
                m_, c_ = o
                t = c_ * psiE[np.arange(self.dE) ^ m_]
                psiE = 0.5 * (psiE - 1j * t)      # i m r -> -1
            # output mode o_k empty:  i o1 o2 = -1
            o = op_mul(self.mE[2 * (2 * K + k)], self.mE[2 * (2 * K + k) + 1])
            m_, c_ = o
            t = c_ * psiE[np.arange(self.dE) ^ m_]
            psiE = 0.5 * (psiE - 1j * t)
        psiE /= np.linalg.norm(psiE)
        # fermionic tensor product in JW order (L, E, R): sign (-1)^{n_E n_R}
        sgn = np.where((self.PE[:, None] < 0) & (parity_diag(self.n)[None, :] < 0), -1.0, 1.0)
        return tfd[:, None, :] * psiE[None, :, None] * sgn[None, :, :]

    # ---- protocol pieces
    def evolve(self, psi, side, t):
        if side == 'L':
            U = (self.VL * np.exp(-1j * self.EL * t)) @ self.VL.conj().T
            return self.apply_block(psi, 0, U)
        U = (self.VR * np.exp(-1j * self.ER * t)) @ self.VR.conj().T
        return self.apply_block(psi, 2, U)

    def fswap(self, psi, blockA, jA, blockB, jB):
        """W = (1 + b a)/sqrt2 with a = (blockA,jA), b = (blockB,jB):  a -> b, b -> -a"""
        t = self.maj(self.maj(psi, blockA, jA), blockB, jB)
        return (psi + t) / np.sqrt(2.0)

    def swap_mode(self, psi, sysblock, sysmode, emode):
        """fermionic SWAP of system mode (Majoranas 2*sysmode, 2*sysmode+1)
        with E-mode emode (E Majoranas 2*emode, 2*emode+1)."""
        for a in range(2):
            psi = self.fswap(psi, sysblock, 2 * sysmode + a, 'E', 2 * emode + a)
        return psi

    def couple(self, psi, mu):
        theta = mu / (2.0 * self.N)
        for j in range(self.N):
            # e^{i theta (i chi_L chi_R)} = cos + i sin (i chi_L chi_R)
            t = self.maj(self.maj(psi, 'R', j), 'L', j)
            psi = np.cos(theta) * psi + 1j * np.sin(theta) * (1j * t)
        return psi

    def protocol(self, beta, t, mu, t_out=None, return_stages=False):
        t_out = t if t_out is None else t_out
        K = self.K
        psi = self.initial_state(beta)
        psi = self.evolve(psi, 'L', -t)
        for k in range(K):
            psi = self.swap_mode(psi, 'L', k, k)          # m_k <-> L mode k
        psi = self.evolve(psi, 'L', t)
        pre = psi
        psi = self.couple(psi, mu)
        post = psi
        psi = self.evolve(psi, 'R', t_out)
        for k in range(K):
            psi = self.swap_mode(psi, 'R', k, 2 * K + k)  # R mode k -> o_k
        if return_stages:
            return pre, post, psi
        return psi

    # ---- fermionic reduced density matrices
    def mode_labels(self):
        K = self.K
        lab = [('L', i) for i in range(self.n)]
        lab += [('m', k) for k in range(K)] + [('r', k) for k in range(K)] + [('o', k) for k in range(K)]
        lab += [('R', i) for i in range(self.n)]
        return lab

    def entropy(self, psi, modes):
        """von Neumann entropy (nats) of the fermionic subsystem `modes`
        (list of global mode indices)."""
        ntot = 2 * self.n + self.nE
        modes = sorted(modes)
        rest = [i for i in range(ntot) if i not in modes]
        order = modes + rest
        T = psi.reshape([2] * ntot)
        # fermionic sign for reordering: (-1)^{sum_{inverted pairs} n_i n_j}
        par = np.zeros([2] * ntot, dtype=np.int8)
        pos = {m: p for p, m in enumerate(order)}
        grids = None
        for i in range(ntot):
            for j in range(i + 1, ntot):
                if pos[i] > pos[j]:
                    shi = [1] * ntot; shi[i] = 2
                    shj = [1] * ntot; shj[j] = 2
                    ni = np.arange(2, dtype=np.int8).reshape(shi)
                    nj = np.arange(2, dtype=np.int8).reshape(shj)
                    par ^= (ni & nj)
        T = T * (1 - 2 * par.astype(np.int8))
        T = np.transpose(T, order)
        dA = 2 ** len(modes)
        A = T.reshape(dA, -1)
        if A.shape[0] <= A.shape[1]:
            rho = A @ A.conj().T
        else:
            rho = A.T @ A.conj()
        ev = np.linalg.eigvalsh(rho)
        ev = ev[ev > 1e-14]
        return float(-(ev * np.log(ev)).sum())

    def groups(self):
        n, K = self.n, self.K
        L = list(range(n))
        m = [n + k for k in range(K)]
        r = [n + K + k for k in range(K)]
        o = [n + 2 * K + k for k in range(K)]
        R = list(range(n + 3 * K, 2 * n + 3 * K))
        return dict(L=L, m=m, r=r, o=o, R=R)

    def mutual(self, psi, A, B):
        S = lambda X: self.entropy(psi, X)
        return S(A) + S(B) - S(A + B)

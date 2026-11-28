import numpy as np, time
from syk_tw import *
S=TWSystem(8,4,K=1,seed=3); g=S.groups(); ln2=np.log(2)
psi0=S.initial_state(2.0)
print("S(r)",S.entropy(psi0,g['r'])/ln2, "I(r:m)",S.mutual(psi0,g['r'],g['m'])/ln2, "S(o)",S.entropy(psi0,g['o']))
print("S(L) TFD beta=2", S.entropy(psi0,g['L']), " (beta=0 would be", S.n*ln2,")")
for mu in [0.0, 6.0, -6.0]:
  psi=S.protocol(2.0, 3.0, mu)
  Iro=S.mutual(psi,g['r'],g['o']); ILm=S.mutual(psi,g['r'],g['L']+g['m'])
  IR=S.mutual(psi,g['r'],g['R']); Irest=S.mutual(psi,g['r'],g['L']+g['m']+g['R'])
  IRo=S.mutual(psi,g['r'],g['R']+g['o'])
  # complement check
  c1=S.entropy(psi,g['r']+g['o']); c2=S.entropy(psi,g['L']+g['m']+g['R'])
  print(f"mu={mu:+.1f} I(r:o)={Iro/ln2:.4f} I(r:Lm)={ILm/ln2:.4f} I(r:R)={IR/ln2:.4f} I(r:Ro)={IRo/ln2:.4f}  sum(ro+rest)={(Iro+Irest)/ln2:.12f}  sum(Lm+Ro)={(ILm+IRo)/ln2:.12f} S(ro)-S(LmR)={c1-c2:.1e} norm={np.linalg.norm(psi):.12f}")
# moment-based cross check of S(ro)
def rho_moments(S,psi,labsE):
    # Majoranas of modes r,o : E-local indices
    import itertools
    ops=[S.mE[j] for j in labsE]
    d=4; # build 4-Majorana rep on 2 qubits
    M=[op_dense(o) for o in block_majoranas(2)]
    rho=np.zeros((4,4),complex)
    for sub in itertools.chain.from_iterable(itertools.combinations(range(4),k) for k in range(5)):
        if len(sub)%2: continue
        v=psi.copy(); G=np.eye(4)
        for a in reversed(sub): v=S.maj(v,'E',labsE[a])
        for a in sub: G=G@M[a]
        ev=np.vdot(psi,v)  # <Gamma_S>
        rho+= ev*np.conj(G.T)  # Tr(rho G)=<G>; rho = 1/4 sum <G_S> G_S^dag
    rho/=4
    w=np.linalg.eigvalsh((rho+rho.conj().T)/2); w=w[w>1e-14]; return -(w*np.log(w)).sum()
K=1; r=2*(K+0); o=2*(2*K+0)
psi=S.protocol(2.0,3.0,6.0)
print("S(ro) moments",rho_moments(S,psi,[r,r+1,o,o+1])," S(ro) fperm",S.entropy(psi,g['r']+g['o']))

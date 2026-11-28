import numpy as np, time
from syk_tw import *
# 1 block algebra
n=3; ms=block_majoranas(n); D=[op_dense(o) for o in ms]
err=max(np.abs(D[a]@D[b]+D[b]@D[a]-2*(a==b)*np.eye(2**n)).max() for a in range(2*n) for b in range(2*n))
print("block Clifford err",err, "hermitian", max(np.abs(d-d.conj().T).max() for d in D))
# 2 global anticommutation
S=TWSystem(8,4,K=1,seed=1)
rng=np.random.default_rng(0)
psi=rng.normal(size=(S.dL,S.dE,S.dR))+1j*rng.normal(size=(S.dL,S.dE,S.dR))
labs=[('L',j) for j in range(8)]+[('E',j) for j in range(6)]+[('R',j) for j in range(8)]
e=0
for i,a in enumerate(labs):
  for j,b in enumerate(labs):
    v=S.maj(S.maj(psi,*b),*a)+S.maj(S.maj(psi,*a),*b)-2*(i==j)*psi
    e=max(e,np.abs(v).max())
print("global Clifford err",e)
# 3 |I> conditions and TFD
I=S.I; e=0
for j in range(8):
  v=S.maj(I,'L',j)-1j*S.apply_pauli(S._diag(I,0,S.PL),2,S.mR[j]); e=max(e,np.abs(v).max())
print("|I> err [(chi_L - i chi_R)|I>]",e,"HR_sign",S.HR_sign,"tfd err",S.tfd_err)
# q=2 sign
S2=TWSystem(8,2,K=1,seed=1); print("q=2 HR_sign",S2.HR_sign,"err",S2.tfd_err)
S6=TWSystem(12,6,K=1,seed=1); print("q=6 HR_sign",S6.HR_sign,"err",S6.tfd_err)
# 4 ground state energy per N, q=4
for N in [12,16,20]:
  t0=time.time(); E=[]
  for s in range(3 if N<20 else 1):
    T=TWSystem(N,4,K=1,seed=100+s); E.append(T.EL[0]/N)
  print(N,"E0/N",np.mean(E),np.std(E),"time",time.time()-t0)
# 5 global TFD condition on the full initial state (registers inserted with fermionic sign)
psi0=S.initial_state(0.0); e=0
for j in range(8):
  e=max(e,np.abs(S.maj(psi0,'L',j)-1j*S.maj(psi0,'R',j)).max())
print("global (chi_L - i chi_R)|Psi_0> err",e)

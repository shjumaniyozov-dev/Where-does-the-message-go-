import numpy as np
from syk_tw import block_majoranas, syk_couplings, syk_hamiltonian
worst=0
for N in [8,12,16]:
  m=block_majoranas(N//2)
  for s in range(5):
    c,J=syk_couplings(N,4,1.0,np.random.default_rng(s))
    H=syk_hamiltonian(m,c,J,4); d=H.shape[0]
    lhs=np.trace(H@H).real/d; rhs=(J**2).sum()/16
    worst=max(worst,abs(lhs/rhs-1)); assert np.allclose(H,H.conj().T)
print("max rel dev Tr H^2/dim vs sum J^2/16:",worst)

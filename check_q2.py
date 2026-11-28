import numpy as np
from gaussian_tw import GaussTW
from check_t0 import formula
ln2=np.log(2)
for N in [16,64]:
  G=GaussTW(N,seed=3); g=G.groups()
  for mu in [6.0, 0.5*N]:
    vals=[G.mutual(G.protocol(0.0,t,mu),g['r'],g['o'])/ln2 for t in [0,1,3,7,15]]
    print(N,mu,"formula",round(formula(mu,N),12),"gauss(t)",np.round(vals,12))

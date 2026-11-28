import numpy as np
from syk_tw import TWSystem
from gaussian_tw import GaussTW
ln2=np.log(2); maxerr=0
for N in [8,12]:
  for seed in [1,2]:
    E=TWSystem(N,2,K=1,seed=seed); Gs=GaussTW(N,K=1,seed=seed)
    ge=E.groups(); gg=Gs.groups()
    for beta,t,mu in [(0.0,2.0,3.0),(4.0,5.0,-8.0),(10.0,8.0,12.0),(2.0,0.5,0.0)]:
      p=E.protocol(beta,t,mu); G=Gs.protocol(beta,t,mu)
      vals=[]
      for A,B in [('r','o'),('r','Lm'),('r','R'),('r','Ro')]:
        a=sum((ge[c] for c in A),[]); b=sum((ge[c] for c in B),[])
        ag=sum((gg[c] for c in A),[]); bg=sum((gg[c] for c in B),[])
        x=E.mutual(p,a,b)/ln2; y=Gs.mutual(G,ag,bg)/ln2; vals.append((x,y)); maxerr=max(maxerr,abs(x-y))
      print(N,seed,beta,t,mu," ".join(f"{x:.6f}/{y:.6f}" for x,y in vals))
print("MAX |ED - Gaussian| =",maxerr)

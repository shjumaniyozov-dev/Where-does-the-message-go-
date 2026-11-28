import numpy as np
from syk_tw import TWSystem
from gaussian_tw import GaussTW
ln2=np.log(2)
def h2(p): 
    p=np.clip(p,1e-300,1); q=np.clip(1-p,1e-300,1); return -(p*np.log2(p)+q*np.log2(q))
def formula(mu,N): s=abs(np.sin(mu/N)); return 2-2*h2((1+s)/2)
S=TWSystem(12,4,K=1,seed=11); g=S.groups()
for mu in [3.,6.,12.,-12.,18.84955592]:
    p=S.protocol(0.0,0.0,mu)
    print(f"q=4 N=12 mu={mu:7.3f}  ED I(r:o)={S.mutual(p,g['r'],g['o'])/ln2:.12f}  formula={formula(mu,12):.12f}  ED I(r:Lm)={S.mutual(p,g['r'],g['L']+g['m'])/ln2:.12f}")
G=GaussTW(200,seed=1); gg=G.groups()
for mu in [10.,50.,-120.]:
    Gm=G.protocol(0.0,0.0,mu); print(f"q=2 N=200 mu={mu} gauss={G.mutual(Gm,gg['r'],gg['o'])/ln2:.12f} formula={formula(mu,200):.12f}")

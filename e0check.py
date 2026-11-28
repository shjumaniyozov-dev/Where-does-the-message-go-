import numpy as np
from syk_tw import block_majoranas, syk_couplings, syk_hamiltonian
res={}
for N,ns in [(10,200),(12,200),(14,100),(16,60),(18,30),(20,12),(22,4)]:
    m=block_majoranas(N//2); E=[]
    for s in range(ns):
        c,J=syk_couplings(N,4,1.0,np.random.default_rng(1000+s))
        H=syk_hamiltonian(m,c,J,4); E.append(np.linalg.eigvalsh(H)[0]/N)
    res[N]=(np.mean(E),np.std(E)/np.sqrt(ns)); print(N,res[N],flush=True)
Ns=np.array(sorted(res)); y=np.array([res[n][0] for n in Ns]); w=1/np.array([res[n][1] for n in Ns])
A=np.vstack([np.ones_like(Ns),1/Ns,1/Ns**2]).T.astype(float)
c,*_=np.linalg.lstsq(A*w[:,None],y*w,rcond=None); print("fit E0/N(inf)=",c)
np.save('e0.npy',np.array([[n,*res[n]] for n in Ns]))

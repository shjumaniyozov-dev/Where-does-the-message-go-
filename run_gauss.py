import numpy as np, time
from gaussian_tw import GaussTW
ln2=np.log(2); t0=time.time()
ts=np.arange(0,6.01,0.25); out={}
for N,ns in [(16,16),(64,8),(256,4)]:
  for beta in (0.0,4.0):
    vals=[]
    for s in range(ns):
      G=GaussTW(N,seed=700+s); g=G.groups()
      row=[]
      for t in ts:
        Gm=G.protocol(beta,t,0.375*N)
        row.append([G.mutual(Gm,g['r'],g['o'])/ln2, G.mutual(Gm,g['r'],g['L']+g['m'])/ln2, G.mutual(Gm,g['r'],g['R'])/ln2])
      vals.append(row)
    out[(N,beta)]=np.array(vals); print(N,beta,time.time()-t0,flush=True)
# mu scan q=2, N=16, t=3
mus=np.arange(-24,24.01,2.0)
for beta in (0.0,4.0,10.0):
  vals=[]
  for s in range(16):
    G=GaussTW(16,seed=700+s); g=G.groups()
    vals.append([[G.mutual(G.protocol(beta,3.0,mu),g['r'],g['o'])/ln2, G.mutual(G.protocol(beta,3.0,mu),g['r'],g['L']+g['m'])/ln2] for mu in mus])
  out[('scan',beta)]=np.array(vals)
np.save('run_G.npy',np.array([out,ts,mus],dtype=object),allow_pickle=True); print('G done',time.time()-t0)

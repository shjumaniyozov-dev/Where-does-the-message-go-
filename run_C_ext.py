"""Additional disorder realizations for run C at the largest sizes (N = 18, 20).
Seeds continue those of run_all.py C (500 + s), so run_C.npy and run_C2.npy never
share a realization.  Output: run_C2.npy (same format as run_C.npy)."""
import time, numpy as np
from multiprocessing import Pool
from run_all import job_C

if __name__ == '__main__':
    t0 = time.time()
    tasks = [(18, 500 + s) for s in range(12, 24)] + [(20, 500 + s) for s in range(6, 16)]
    with Pool(2) as P:
        out = P.map(job_C, tasks, chunksize=1)
    np.save('run_C2.npy', np.array(out, dtype=object), allow_pickle=True)
    print('C2 done', time.time() - t0)

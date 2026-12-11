import sys, time
sys.path[:0] = ["W:/Multiphase_Weta/pylibs", "W:/Multiphase_Weta/python"]
import numpy as np
print("numpy", np.__version__, np.__file__)
import cupy as cp
print("cupy", cp.__version__, "devices", cp.cuda.runtime.getDeviceCount())
for i in range(cp.cuda.runtime.getDeviceCount()):
    pr = cp.cuda.runtime.getDeviceProperties(i)
    print(i, pr["name"].decode(), "cc %d.%d" % (pr["major"], pr["minor"]), "mem %.1f GB" % (pr["totalGlobalMem"] / 1e9))
a = cp.arange(10, dtype=cp.float64); print("sum", float(a.sum()))
from mpweta import solver as S, gpu_kernels as GK
rng = np.random.default_rng(1)
for d, shape in ((2, (40, 30)), (3, (24, 20, 16))):
    x = rng.uniform(0, 1, (20000, d)) * np.array(shape) * 0.1
    v = rng.normal(size=20000)
    off = (0.0,) + (0.5,) * (d - 1)
    fs = tuple(s + (1 if a == 0 else 0) for a, s in enumerate(shape))
    S.set_backend("cpu"); a = S.p2g(x, v, 0.1, off, fs); ga = S.g2p(x, a, 0.1, off)
    b = GK.p2g(cp.asarray(x), cp.asarray(v), 0.1, off, fs).get()
    gb = GK.g2p(cp.asarray(x), cp.asarray(a), 0.1, off).get()
    print("dim", d, "p2g err", np.abs(a - b).max(), "g2p err", np.abs(ga - gb).max())

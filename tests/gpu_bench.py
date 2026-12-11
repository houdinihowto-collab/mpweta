import sys, time
sys.path[:0] = ["W:/Multiphase_Weta/pylibs", "W:/Multiphase_Weta/python"]
import numpy as np
from mpweta import solver as S

def run(label, params, box, ppc, frames, obstacles=None):
    q = S.merged_params(params)
    P, V = S.box_particles(box[0], box[1], q["h"], ppc=ppc, jitter=0.3, seed=1)
    st = S.new_state(P, V, params=q)
    if obstacles:
        S.set_solid(st, q, S.sdf_boxes(q, obstacles))
    V0 = V.sum(); t0 = time.time(); its = 0; sub = 0
    for f in range(frames):
        st, s = S.step(st, q, 1 / 24); its += s["cg_iters"]; sub += s["substeps"]
    dt = time.time() - t0
    print("%-28s cells=%8d parts=%7d  %.2f s/frame  substeps=%d  iters=%d  dV=%.1e  meanY=%.4f  dev=%s"
          % (label, int(np.prod(S.cell_shape(q))), st["x"].shape[0], dt / frames, sub, its,
             st["vol"].sum() / V0 - 1, st["x"][:, 1].mean(), s["device"]), flush=True)
    return st

base = dict(dim=3, nx=48, ny=32, nz=24, h=0.05)
obs = [((1.5, -1, 0.4), (1.7, 0.5, 0.8))]
box = ((0, 0, 0), (0.8, 1.2, 1.2))
which = sys.argv[1]
if which == "small":
    run("CPU amg 48x32x24", dict(base, device="cpu"), box, 8, 12, obs)
    run("CPU pcg 48x32x24", dict(base, device="cpu", pressure_solver="pcg"), box, 8, 12, obs)
    run("GPU 48x32x24 (warm-up)", dict(base, device="gpu"), box, 8, 2, obs)
    run("GPU 48x32x24", dict(base, device="gpu"), box, 8, 12, obs)
elif which == "big":
    big = dict(dim=3, nx=128, ny=80, nz=64, h=0.01875, device="gpu")
    run("GPU 128x80x64", big, box, 8, 12, obs)
elif which == "bigcpu":
    big = dict(dim=3, nx=128, ny=80, nz=64, h=0.01875, device="cpu", pressure_solver="pcg")
    run("CPU pcg 128x80x64", big, box, 8, 3, obs)
elif which == "biggpu3":
    big = dict(dim=3, nx=128, ny=80, nz=64, h=0.01875, device="gpu")
    run("GPU 128x80x64 (warm)", big, box, 8, 1, obs)
    run("GPU 128x80x64", big, box, 8, 3, obs)

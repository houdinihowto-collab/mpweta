"""
mpweta.kernels  --  P2G / G2P con B-spline cuadratica acelerados con Numba (2D y 3D).
Si Numba no esta, OK = False y solver.py usa la version NumPy.
"""
import numpy as np

try:
    import numba as nb
    OK = True
except Exception:  # pragma: no cover
    OK = False


if OK:
    @nb.njit(cache=True, inline="always")
    def _w(f, k):
        if k == 0:
            return 0.5 * (1.5 - f) ** 2
        elif k == 1:
            return 0.75 - (f - 1.0) ** 2
        return 0.5 * (f - 0.5) ** 2

    @nb.njit(cache=True)
    def _p2g2(x, vals, h, off, shape):
        out = np.zeros(shape[0] * shape[1])
        for p in range(x.shape[0]):
            gx = x[p, 0] / h - off[0]; gy = x[p, 1] / h - off[1]
            bx = int(np.floor(gx - 0.5)); by = int(np.floor(gy - 0.5))
            fx = gx - bx; fy = gy - by
            for a in range(3):
                i = bx + a
                if i < 0 or i >= shape[0]:
                    continue
                wa = _w(fx, a)
                for b in range(3):
                    j = by + b
                    if j < 0 or j >= shape[1]:
                        continue
                    out[i * shape[1] + j] += wa * _w(fy, b) * vals[p]
        return out

    @nb.njit(cache=True)
    def _p2g3(x, vals, h, off, shape):
        out = np.zeros(shape[0] * shape[1] * shape[2])
        s12 = shape[1] * shape[2]
        for p in range(x.shape[0]):
            gx = x[p, 0] / h - off[0]; gy = x[p, 1] / h - off[1]; gz = x[p, 2] / h - off[2]
            bx = int(np.floor(gx - 0.5)); by = int(np.floor(gy - 0.5)); bz = int(np.floor(gz - 0.5))
            fx = gx - bx; fy = gy - by; fz = gz - bz
            for a in range(3):
                i = bx + a
                if i < 0 or i >= shape[0]:
                    continue
                wa = _w(fx, a) * vals[p]
                for b in range(3):
                    j = by + b
                    if j < 0 or j >= shape[1]:
                        continue
                    wb = wa * _w(fy, b)
                    for c in range(3):
                        k = bz + c
                        if k < 0 or k >= shape[2]:
                            continue
                        out[i * s12 + j * shape[2] + k] += wb * _w(fz, c)
        return out

    @nb.njit(cache=True, parallel=True)
    def _g2p2(x, grid, h, off, shape):
        out = np.zeros(x.shape[0])
        for p in nb.prange(x.shape[0]):
            gx = x[p, 0] / h - off[0]; gy = x[p, 1] / h - off[1]
            bx = int(np.floor(gx - 0.5)); by = int(np.floor(gy - 0.5))
            fx = gx - bx; fy = gy - by
            acc = 0.0
            for a in range(3):
                i = bx + a
                if i < 0 or i >= shape[0]:
                    continue
                wa = _w(fx, a)
                for b in range(3):
                    j = by + b
                    if j < 0 or j >= shape[1]:
                        continue
                    acc += wa * _w(fy, b) * grid[i * shape[1] + j]
            out[p] = acc
        return out

    @nb.njit(cache=True, parallel=True)
    def _g2p3(x, grid, h, off, shape):
        out = np.zeros(x.shape[0])
        s12 = shape[1] * shape[2]
        for p in nb.prange(x.shape[0]):
            gx = x[p, 0] / h - off[0]; gy = x[p, 1] / h - off[1]; gz = x[p, 2] / h - off[2]
            bx = int(np.floor(gx - 0.5)); by = int(np.floor(gy - 0.5)); bz = int(np.floor(gz - 0.5))
            fx = gx - bx; fy = gy - by; fz = gz - bz
            acc = 0.0
            for a in range(3):
                i = bx + a
                if i < 0 or i >= shape[0]:
                    continue
                wa = _w(fx, a)
                for b in range(3):
                    j = by + b
                    if j < 0 or j >= shape[1]:
                        continue
                    wb = wa * _w(fy, b)
                    for c in range(3):
                        k = bz + c
                        if k < 0 or k >= shape[2]:
                            continue
                        acc += wb * _w(fz, c) * grid[i * s12 + j * shape[2] + k]
            out[p] = acc
        return out


def p2g(x, vals, h, off, shape):
    if x.shape[1] == 2:
        return _p2g2(x, vals, h, off, shape)
    return _p2g3(x, vals, h, off, shape)


def g2p(x, grid, h, off, shape):
    if x.shape[1] == 2:
        return _g2p2(x, grid, h, off, shape)
    return _g2p3(x, grid, h, off, shape)

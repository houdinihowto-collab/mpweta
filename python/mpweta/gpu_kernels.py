"""
mpweta.gpu_kernels  --  P2G / G2P (B-spline cuadratica) en CUDA via CuPy RawKernel.

P2G usa atomicAdd en double (sm_60+). Mismas formulas que kernels.py (Numba) y que
la version NumPy de solver.py, para poder comparar resultados.
"""
import cupy as cp

_SRC = r'''
__device__ __forceinline__ double bw(double f, int k) {
    if (k == 0) { double t = 1.5 - f; return 0.5 * t * t; }
    if (k == 1) { double t = f - 1.0; return 0.75 - t * t; }
    double t = f - 0.5; return 0.5 * t * t;
}

extern "C" __global__
void p2g2(const double* x, const double* vals, double* out, const int n,
          const double h, const double ox, const double oy, const int sx, const int sy) {
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= n) return;
    double gx = x[2*p] / h - ox, gy = x[2*p+1] / h - oy;
    int bx = (int)floor(gx - 0.5), by = (int)floor(gy - 0.5);
    double fx = gx - bx, fy = gy - by;
    double v = vals[p];
    for (int a = 0; a < 3; a++) {
        int i = bx + a; if (i < 0 || i >= sx) continue;
        double wa = bw(fx, a) * v;
        for (int b = 0; b < 3; b++) {
            int j = by + b; if (j < 0 || j >= sy) continue;
            atomicAdd(&out[i * sy + j], wa * bw(fy, b));
        }
    }
}

extern "C" __global__
void p2g3(const double* x, const double* vals, double* out, const int n,
          const double h, const double ox, const double oy, const double oz,
          const int sx, const int sy, const int sz) {
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= n) return;
    double gx = x[3*p] / h - ox, gy = x[3*p+1] / h - oy, gz = x[3*p+2] / h - oz;
    int bx = (int)floor(gx - 0.5), by = (int)floor(gy - 0.5), bz = (int)floor(gz - 0.5);
    double fx = gx - bx, fy = gy - by, fz = gz - bz;
    double v = vals[p];
    long s12 = (long)sy * sz;
    for (int a = 0; a < 3; a++) {
        int i = bx + a; if (i < 0 || i >= sx) continue;
        double wa = bw(fx, a) * v;
        for (int b = 0; b < 3; b++) {
            int j = by + b; if (j < 0 || j >= sy) continue;
            double wb = wa * bw(fy, b);
            for (int c = 0; c < 3; c++) {
                int k = bz + c; if (k < 0 || k >= sz) continue;
                atomicAdd(&out[i * s12 + (long)j * sz + k], wb * bw(fz, c));
            }
        }
    }
}

extern "C" __global__
void g2p2(const double* x, const double* grid, double* out, const int n,
          const double h, const double ox, const double oy, const int sx, const int sy) {
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= n) return;
    double gx = x[2*p] / h - ox, gy = x[2*p+1] / h - oy;
    int bx = (int)floor(gx - 0.5), by = (int)floor(gy - 0.5);
    double fx = gx - bx, fy = gy - by;
    double acc = 0.0;
    for (int a = 0; a < 3; a++) {
        int i = bx + a; if (i < 0 || i >= sx) continue;
        double wa = bw(fx, a);
        for (int b = 0; b < 3; b++) {
            int j = by + b; if (j < 0 || j >= sy) continue;
            acc += wa * bw(fy, b) * grid[i * sy + j];
        }
    }
    out[p] = acc;
}

extern "C" __global__
void g2p3(const double* x, const double* grid, double* out, const int n,
          const double h, const double ox, const double oy, const double oz,
          const int sx, const int sy, const int sz) {
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= n) return;
    double gx = x[3*p] / h - ox, gy = x[3*p+1] / h - oy, gz = x[3*p+2] / h - oz;
    int bx = (int)floor(gx - 0.5), by = (int)floor(gy - 0.5), bz = (int)floor(gz - 0.5);
    double fx = gx - bx, fy = gy - by, fz = gz - bz;
    long s12 = (long)sy * sz;
    double acc = 0.0;
    for (int a = 0; a < 3; a++) {
        int i = bx + a; if (i < 0 || i >= sx) continue;
        double wa = bw(fx, a);
        for (int b = 0; b < 3; b++) {
            int j = by + b; if (j < 0 || j >= sy) continue;
            double wb = wa * bw(fy, b);
            for (int c = 0; c < 3; c++) {
                int k = bz + c; if (k < 0 || k >= sz) continue;
                acc += wb * bw(fz, c) * grid[i * s12 + (long)j * sz + k];
            }
        }
    }
    out[p] = acc;
}
'''

_mod = cp.RawModule(code=_SRC)
_k = {name: _mod.get_function(name) for name in ("p2g2", "p2g3", "g2p2", "g2p3")}
_BS = 256


def _prep(x):
    return cp.ascontiguousarray(x, dtype=cp.float64)


def p2g(x, vals, h, off, shape):
    shape = tuple(int(s) for s in shape)
    out = cp.zeros(_size(shape), dtype=cp.float64)
    n = int(x.shape[0])
    if n == 0:
        return out.reshape(shape)
    x = _prep(x); v = cp.ascontiguousarray(vals, dtype=cp.float64)
    grid = ((n + _BS - 1) // _BS,)
    if x.shape[1] == 2:
        _k["p2g2"](grid, (_BS,), (x, v, out, cp.int32(n), cp.float64(h), cp.float64(off[0]), cp.float64(off[1]),
                                  cp.int32(shape[0]), cp.int32(shape[1])))
    else:
        _k["p2g3"](grid, (_BS,), (x, v, out, cp.int32(n), cp.float64(h), cp.float64(off[0]), cp.float64(off[1]),
                                  cp.float64(off[2]), cp.int32(shape[0]), cp.int32(shape[1]), cp.int32(shape[2])))
    return out.reshape(shape)


def g2p(x, grid, h, off):
    n = int(x.shape[0])
    out = cp.zeros(n, dtype=cp.float64)
    if n == 0:
        return out
    shape = tuple(int(s) for s in grid.shape)
    x = _prep(x); g = cp.ascontiguousarray(grid, dtype=cp.float64).ravel()
    blocks = ((n + _BS - 1) // _BS,)
    if x.shape[1] == 2:
        _k["g2p2"](blocks, (_BS,), (x, g, out, cp.int32(n), cp.float64(h), cp.float64(off[0]), cp.float64(off[1]),
                                    cp.int32(shape[0]), cp.int32(shape[1])))
    else:
        _k["g2p3"](blocks, (_BS,), (x, g, out, cp.int32(n), cp.float64(h), cp.float64(off[0]), cp.float64(off[1]),
                                    cp.float64(off[2]), cp.int32(shape[0]), cp.int32(shape[1]), cp.int32(shape[2])))
    return out


def _size(shape):
    s = 1
    for v in shape:
        s *= v
    return s


# ---------------------------------------------------------------------------
# PCG (Jacobi) fusionado para el Poisson de presion: stencil 5/7 puntos en un
# solo kernel y actualizaciones vectoriales fusionadas, sin sincronizar con la
# CPU salvo para comprobar la convergencia cada 'check' iteraciones.
# ---------------------------------------------------------------------------
_STENCIL_SRC = r'''
extern "C" __global__
void applyA(const double* v, const double* diag, const double* bx, const double* by, const double* bz,
            double* out, const int nx, const int ny, const int nz) {
    long id = (long)blockDim.x * blockIdx.x + threadIdx.x;
    long N = (long)nx * ny * nz;
    if (id >= N) return;
    int k = id % nz; long t = id / nz; int j = t % ny; int i = t / ny;
    double r = diag[id] * v[id];
    // caras x: bx tiene forma (nx-1, ny, nz)
    if (i > 0)      r -= bx[((long)(i - 1) * ny + j) * nz + k] * v[id - (long)ny * nz];
    if (i < nx - 1) r -= bx[((long)i * ny + j) * nz + k]       * v[id + (long)ny * nz];
    // caras y: by tiene forma (nx, ny-1, nz)
    if (j > 0)      r -= by[((long)i * (ny - 1) + (j - 1)) * nz + k] * v[id - nz];
    if (j < ny - 1) r -= by[((long)i * (ny - 1) + j) * nz + k]       * v[id + nz];
    // caras z: bz tiene forma (nx, ny, nz-1)
    if (nz > 1) {
        if (k > 0)      r -= bz[((long)i * ny + j) * (nz - 1) + (k - 1)] * v[id - 1];
        if (k < nz - 1) r -= bz[((long)i * ny + j) * (nz - 1) + k]       * v[id + 1];
    }
    out[id] = r;
}
'''
_smod = cp.RawModule(code=_STENCIL_SRC)
_applyA = _smod.get_function("applyA")

_upd_xr = cp.ElementwiseKernel(
    "float64 p, float64 Ap, raw float64 rz, raw float64 pAp", "float64 x, float64 r",
    "double a = rz[0] / pAp[0]; x += a * p; r -= a * Ap;", "mp_upd_xr")
_upd_p = cp.ElementwiseKernel(
    "float64 inv, float64 r, raw float64 rznew, raw float64 rz", "float64 p",
    "p = inv * r + (rznew[0] / rz[0]) * p;", "mp_upd_p")
_dot = cp.ReductionKernel("float64 a, float64 b", "float64 y", "a * b", "a + b", "y = a", "0", "mp_dot")
_dot3 = cp.ReductionKernel("float64 a, float64 b, float64 c", "float64 y", "a * b * c", "a + b", "y = a", "0",
                           "mp_dot3")


def pcg(diag, bint, rhs, x0, tol, maxit, check=10):
    """diag, rhs, x0: (nx,ny[,nz]); bint: caras interiores por eje (ya divididas por h^2)."""
    shape = diag.shape
    if len(shape) == 2:
        nx, ny, nz = shape[0], shape[1], 1
        bx = cp.ascontiguousarray(bint[0]); by = cp.ascontiguousarray(bint[1])
        bz = cp.zeros(1)
    else:
        nx, ny, nz = shape
        bx, by, bz = (cp.ascontiguousarray(b) for b in bint)
    diag = cp.ascontiguousarray(diag).ravel()
    inv = 1.0 / diag
    N = diag.size
    blocks = ((N + _BS - 1) // _BS,)
    args = (cp.int32(nx), cp.int32(ny), cp.int32(nz))

    def A(v, out):
        _applyA(blocks, (_BS,), (v, diag, bx, by, bz, out) + args)
        return out

    x = cp.ascontiguousarray(x0).ravel().copy()
    b = cp.ascontiguousarray(rhs).ravel()
    Ap = cp.empty_like(x)
    r = b - A(x, Ap)
    p = inv * r
    rz = _dot3(r, inv, r)
    bnorm = float(cp.sqrt(_dot(b, b))) + 1e-30
    thr = tol * bnorm
    it = 0
    while it < maxit:
        A(p, Ap)
        pAp = _dot(p, Ap)
        _upd_xr(p, Ap, rz, pAp, x, r)
        it += 1
        if it % check == 0 and float(cp.sqrt(_dot(r, r))) < thr:
            break
        rznew = _dot3(r, inv, r)
        _upd_p(inv, r, rznew, rz, p)
        rz = rznew
    return x.reshape(shape), it

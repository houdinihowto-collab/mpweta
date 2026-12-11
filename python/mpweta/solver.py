"""
mpweta.solver  --  solver multifase unificado multi-escala (2D y 3D)

Basado en: Wretborn, Stomakhin & Batty, "A Unified Multi-Scale Method for
Simulating Two-Phase Immiscible Flows", SIGGRAPH Asia 2026.

Representacion
  * Fase sumergida (agua): particulas Lagrangianas con volumen V_q (FLIP).
  * Fase ambiente (aire): campo Euleriano en la misma malla MAC, phi_a = 1 - phi_s.
  * Malla MAC de dimension d (2 o 3), celdas de lado h. Eje 1 (Y) es "arriba".
    Velocidad en caras: componente a vive en una malla con forma cells + e_a.

Paso (Alg. 1 del paper):
  0. Emisores (mantener lleno) y sumideros.
  1. Advectar el aire (semi-Lagrangiano RK2).
  2. Rasterizar phi_s y momento del agua (B-spline cuadratica; particulas
     reflejadas en las paredes del dominio solo para phi).
  3. Correccion de fraccion (clamp, closing morfologico, rampa seno interior).
  4. Clasificar regiones dispersas (alpha = min(phi_s/phi_UR, 1)).
  5. Cierre: drag lineal (Strubelj-Tiselj mezclado con Stokes), drag
     cuadratico, masa virtual.
  6. Fuerzas explicitas (gravedad).
  7. Proyeccion de presion acoplada (se eliminan las dos velocidades -> Poisson
     SPD de coeficiente variable), CG + AMG, Picard por el drag cuadratico.
  8. FLIP, advecion RK2 de particulas, proyeccion fuera de solidos, splitting.

Solidos: SDF en centros de celda (negativo dentro). Celdas solidas fuera del
sistema de presion; caras que tocan un solido tienen velocidad normal 0.

Depende de NumPy; usa SciPy + PyAMG (recomendado) y Numba si estan.
"""
import math
import itertools
import numpy as np

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    HAVE_SCIPY = False
try:
    import pyamg
    HAVE_PYAMG = True
except Exception:  # pragma: no cover
    HAVE_PYAMG = False
try:
    from . import kernels as K   # Numba (opcional)
    HAVE_NUMBA = K.OK
except Exception:  # pragma: no cover
    K = None
    HAVE_NUMBA = False

# ---------------------------------------------------------------------------
# Backend: xp = numpy (CPU) o cupy (GPU). Todo el solver usa xp.
# ---------------------------------------------------------------------------
xp = np
GPU = False
GK = None


def set_backend(device="cpu", gpu_id=0):
    """device: 'cpu' o 'gpu'. En GPU usa CuPy + kernels CUDA propios."""
    global xp, GPU, GK
    if device == "gpu":
        import cupy
        from . import gpu_kernels
        cupy.cuda.Device(int(gpu_id)).use()
        xp, GPU, GK = cupy, True, gpu_kernels
    else:
        xp, GPU, GK = np, False, None
    return xp


def to_dev(a):
    return None if a is None else xp.asarray(a)


def to_host(a):
    if a is None:
        return None
    return a.get() if hasattr(a, "get") else np.asarray(a)


_ARR_KEYS = ("x", "v", "vol", "vol0", "age", "p", "sdf", "solid", "phi", "alpha")


def state_to(st, fn):
    for k in _ARR_KEYS:
        if k in st and st[k] is not None:
            st[k] = fn(st[k])
    st["ua"] = [fn(u) for u in st["ua"]]
    return st


# --------------------------------------------------------------------------
# Parametros por defecto (mismos nombres que los parametros del null de control)
# --------------------------------------------------------------------------
DEFAULTS = dict(
    dim=2,
    nx=160, ny=120, nz=1, h=0.025,    # malla (nz solo en 3D)
    rho_s=1000.0, rho_a=1.2,          # densidades (agua, aire)
    mu_a=1.8e-5,                      # viscosidad del aire (drag de Stokes)
    gravity=-9.81,
    phi_R=0.5, phi_UR=0.3,            # umbrales del paper
    gamma_fac=1e-4,                   # gamma = gamma_fac * dt (relajacion estratificada)
    psi_r=0.1,                        # escala del radio efectivo disperso
    psi_NL=1.0, psi_VM=0.5,           # escala drag no lineal, masa virtual
    drag_cd=0.44,                     # coeficiente de arrastre (regimen de Newton)
    flip=0.95,                        # nu de FLIP
    cfl=1.0, max_substeps=20,
    picard_iters=2,
    corr_depth=3,                     # profundidad (celdas) de la rampa de correccion
    split_enable=1, split_speed=2.0, split_age=0.05, split_minfrac=0.05,
    max_particles=2000000,
    open_top=1,
    tol=1e-6, maxiter=200,
    seed=0,
    init_ppc=4,                       # particulas por celda si la fuente no trae 'vol'
    emit_enable=1, emit_phi=0.5,      # emisor: rellena donde phi < emit_phi
    emit_override_v=1,                # fuerza la velocidad del emisor dentro de su caja
    sink_xmax=0,                      # borra agua junto a la pared +X (salida)
    device="cpu",                     # "cpu" (NumPy/Numba/PyAMG) o "gpu" (CuPy)
    gpu_id=0,                         # indice CUDA de la GPU
    pressure_solver="amg",            # "amg" (CPU, PyAMG) o "pcg" (CPU o GPU, sin matriz)
    pcg_maxiter=2000,
    sink_width=2,                     # ancho del sumidero en celdas (la pared +X pasa a ser salida abierta)
)


def merged_params(p=None):
    q = dict(DEFAULTS)
    if p:
        q.update({k: v for k, v in p.items() if v is not None})
    for k in ("dim", "nx", "ny", "nz"):
        q[k] = int(q[k])
    if q["dim"] == 2:
        q["nz"] = 1
    return q


def cell_shape(q):
    return (q["nx"], q["ny"]) if q["dim"] == 2 else (q["nx"], q["ny"], q["nz"])


def face_shape(cs, a):
    s = list(cs); s[a] += 1
    return tuple(s)


def off_cell(d):
    return (0.5,) * d


def off_face(d, a):
    return tuple(0.0 if b == a else 0.5 for b in range(d))


def _sl(d, a, s):
    """tupla de slices: s en el eje a, ':' en el resto."""
    t = [slice(None)] * d; t[a] = s
    return tuple(t)


# --------------------------------------------------------------------------
# Interpolacion particula <-> malla (B-spline cuadratica)
# --------------------------------------------------------------------------
def _bspline2(xg):
    base = xp.floor(xg - 0.5).astype(xp.int64)
    f = xg - base
    w = xp.empty((xg.shape[0], 3))
    w[:, 0] = 0.5 * (1.5 - f) ** 2
    w[:, 1] = 0.75 - (f - 1.0) ** 2
    w[:, 2] = 0.5 * (f - 0.5) ** 2
    return base, w


def _stencil(x, h, off, shape):
    d = x.shape[1]
    bw = [_bspline2(x[:, a] / h - off[a]) for a in range(d)]
    n = x.shape[0]
    m = 3 ** d
    idx = xp.zeros((n, m), dtype=xp.int64)
    ww = xp.ones((n, m))
    for k, combo in enumerate(itertools.product(range(3), repeat=d)):
        flat = xp.zeros(n, dtype=xp.int64)
        ok = xp.ones(n, dtype=bool)
        for a in range(d):
            i = bw[a][0] + combo[a]
            ok &= (i >= 0) & (i < shape[a])
            flat = flat * shape[a] + i
            ww[:, k] *= bw[a][1][:, combo[a]]
        idx[:, k] = xp.where(ok, flat, 0)
        ww[:, k] = xp.where(ok, ww[:, k], 0.0)
    return idx, ww


def p2g(x, vals, h, off, shape):
    if GPU:
        return GK.p2g(x, vals, h, off, shape)
    if HAVE_NUMBA and x.shape[0]:
        return K.p2g(xp.ascontiguousarray(x), xp.ascontiguousarray(vals, dtype=xp.float64),
                     float(h), xp.asarray(off, dtype=xp.float64), xp.asarray(shape, dtype=xp.int64)).reshape(shape)
    idx, ww = _stencil(x, h, off, shape)
    size = int(xp.prod(shape))
    out = xp.bincount(idx.ravel(), weights=(ww * vals[:, None]).ravel(), minlength=size)
    return out.reshape(shape)


def g2p(x, grid, h, off):
    if GPU:
        return GK.g2p(x, grid, h, off)
    if HAVE_NUMBA and x.shape[0]:
        return K.g2p(xp.ascontiguousarray(x), xp.ascontiguousarray(grid, dtype=xp.float64).ravel(),
                     float(h), xp.asarray(off, dtype=xp.float64), xp.asarray(grid.shape, dtype=xp.int64))
    idx, ww = _stencil(x, h, off, grid.shape)
    return (grid.ravel()[idx] * ww).sum(axis=1)


# --------------------------------------------------------------------------
# Interpolacion multilineal (aire, SDF)
# --------------------------------------------------------------------------
def lerp(grid, x, h, off):
    d = x.shape[1]
    i0, fr = [], []
    for a in range(d):
        g = xp.clip(x[:, a] / h - off[a], 0, grid.shape[a] - 1.000001)
        i = xp.floor(g).astype(xp.int64)
        i0.append(i); fr.append(g - i)
    out = xp.zeros(x.shape[0])
    for combo in itertools.product((0, 1), repeat=d):
        w = xp.ones(x.shape[0]); ind = []
        for a in range(d):
            ind.append(xp.minimum(i0[a] + combo[a], grid.shape[a] - 1))
            w *= fr[a] if combo[a] else (1 - fr[a])
        out += w * grid[tuple(ind)]
    return out


def node_positions(shape, h, off):
    grids = xp.meshgrid(*[xp.arange(s) for s in shape], indexing="ij")
    return xp.stack([(g + off[a]) * h for a, g in enumerate(grids)], axis=-1).reshape(-1, len(shape))


def vel_at(x, ua, h):
    d = x.shape[1]
    return xp.stack([lerp(ua[a], x, h, off_face(d, a)) for a in range(d)], axis=1)


def advect_air(ua, dt, h):
    d = len(ua)
    out = []
    for a in range(d):
        off = off_face(d, a)
        X = node_positions(ua[a].shape, h, off)
        v1 = vel_at(X, ua, h)
        v2 = vel_at(X - 0.5 * dt * v1, ua, h)
        out.append(lerp(ua[a], X - dt * v2, h, off).reshape(ua[a].shape))
    return out


# --------------------------------------------------------------------------
# Morfologia (sin SciPy)
# --------------------------------------------------------------------------
def _dilate(m):
    o = m.copy()
    for a in range(m.ndim):
        o[_sl(m.ndim, a, slice(1, None))] |= m[_sl(m.ndim, a, slice(None, -1))]
        o[_sl(m.ndim, a, slice(None, -1))] |= m[_sl(m.ndim, a, slice(1, None))]
    return o


def _erode(m, open_top):
    # las paredes del dominio cuentan como "dentro"; el techo abierto no
    pad = xp.pad(m, 1, mode="edge")
    if open_top:
        pad[_sl(m.ndim, 1, -1)] = False
    o = m.copy()
    core = tuple(slice(1, -1) for _ in range(m.ndim))
    for a in range(m.ndim):
        lo = list(core); lo[a] = slice(0, -2)
        hi = list(core); hi[a] = slice(2, None)
        o &= pad[tuple(lo)]; o &= pad[tuple(hi)]
    return o


def fraction_correction(phi, phi_R, depth, solid=None, open_top=True):
    phi = xp.clip(phi, 0.0, 1.0)
    m = phi > phi_R
    if not m.any():
        return phi
    if solid is not None:
        m = m | solid
    closed = _erode(_dilate(m), open_top)
    d = xp.zeros(phi.shape)
    cur = closed.copy()
    for k in range(1, depth + 2):
        d[cur] = k
        cur = _erode(cur, open_top)
        if not cur.any():
            break
    s = xp.clip((d - 1.0) / max(depth - 1.0, 1.0), 0.0, 1.0)
    s = xp.where(closed, xp.sin(0.5 * math.pi * s), 0.0)
    out = phi + (1.0 - phi) * s
    if solid is not None:
        out[solid] = 0.0
    return out


def cell_to_faces(c, a):
    d = c.ndim
    f = xp.empty(face_shape(c.shape, a))
    f[_sl(d, a, slice(1, -1))] = 0.5 * (c[_sl(d, a, slice(None, -1))] + c[_sl(d, a, slice(1, None))])
    f[_sl(d, a, 0)] = c[_sl(d, a, 0)]
    f[_sl(d, a, -1)] = c[_sl(d, a, -1)]
    return f


def open_sides(q):
    """Lados del dominio con presion Dirichlet p=0: (eje, lado) con lado -1 = maximo."""
    out = []
    if q["open_top"]:
        out.append((1, -1))
    if q["sink_xmax"]:
        out.append((0, -1))
    return out


def dirichlet_values(q, a, side):
    """Presion hidrostatica del aire en las celdas fantasma de un lado abierto
    (p = rho_a * |g| * (L_y - y), cero en el techo)."""
    d, h = q["dim"], q["h"]
    cs = cell_shape(q)
    shp = list(cs); shp[a] = 1
    X = node_positions(tuple(shp), h, off_cell(d)).reshape(tuple(shp) + (d,))
    X = X[_sl(d, a, 0)]
    y = X[..., 1] if a != 1 else xp.full(X.shape[:-1], (cs[1] + 0.5) * h)
    Ly = cs[1] * h
    return q["rho_a"] * (-q["gravity"]) * (Ly - y)


def solid_faces(solid, a, opens):
    """True en caras donde la velocidad normal es 0 (paredes del dominio o solido)."""
    d = solid.ndim
    f = xp.zeros(face_shape(solid.shape, a), dtype=bool)
    f[_sl(d, a, slice(1, -1))] = solid[_sl(d, a, slice(None, -1))] | solid[_sl(d, a, slice(1, None))]
    f[_sl(d, a, 0)] = True
    f[_sl(d, a, -1)] = True
    if (a, -1) in opens:
        f[_sl(d, a, -1)] = solid[_sl(d, a, -1)]
    return f


def inflow_faces(q, emitter):
    """Caras de pared del dominio cubiertas por la caja del emisor: entrada de caudal
    con la velocidad del emisor (asi el emisor no 'aspira' aire por las rendijas)."""
    d, h = q["dim"], q["h"]
    cs = cell_shape(q)
    res = []
    if emitter is None or emitter["x"].shape[0] == 0 or not q["emit_enable"]:
        return [None] * d, None
    sp_ = float(emitter["vol"].mean()) ** (1.0 / d)
    ex = to_host(emitter["x"])
    lo = ex.min(axis=0) - 0.5 * sp_
    hi = ex.max(axis=0) + 0.5 * sp_
    vel = to_host(emitter["v"]).mean(axis=0)
    for a in range(d):
        fs = face_shape(cs, a)
        X = node_positions(fs, h, off_face(d, a)).reshape(fs + (d,))
        m = xp.zeros(fs, dtype=bool)
        for side, wall in ((0, 0.0), (-1, cs[a] * h)):
            Xs = X[_sl(d, a, side)]
            if abs(wall - min(max(wall, lo[a]), hi[a])) > 1.0 * h:
                continue
            ok = xp.ones(Xs.shape[:-1], dtype=bool)
            for b in range(d):
                if b != a:
                    ok = ok & (Xs[..., b] >= float(lo[b])) & (Xs[..., b] <= float(hi[b]))
            m[_sl(d, a, side)] = ok
        res.append(m if bool(m.any()) else None)
    return res, [float(v) for v in vel]


# --------------------------------------------------------------------------
# Estado
# --------------------------------------------------------------------------
def new_state(P, V, vel=None, params=None):
    q = merged_params(params)
    d = q["dim"]
    cs = cell_shape(q)
    P = np.asarray(P, float).reshape(-1, d)
    n = P.shape[0]
    return dict(
        x=P.copy(),
        v=(np.zeros((n, d)) if vel is None else np.asarray(vel, float).reshape(-1, d).copy()),
        vol=np.asarray(V, float).reshape(-1).copy(),
        vol0=np.asarray(V, float).reshape(-1).copy(),
        age=np.zeros(n),
        ua=[np.zeros(face_shape(cs, a)) for a in range(d)],
        p=np.zeros(cs),
        time=0.0,
    )


def set_solid(st, q, sdf=None):
    """sdf: array en centros de celda (negativo dentro) o None."""
    cs = cell_shape(q)
    if sdf is None:
        st["sdf"] = None
        st["solid"] = np.zeros(cs, dtype=bool)
    else:
        sdf = np.asarray(sdf, dtype=np.float64).reshape(cs)
        st["sdf"] = sdf
        st["solid"] = sdf < 0.0


def particle_radius(vol, d):
    return xp.sqrt(vol / math.pi) if d == 2 else xp.cbrt(3.0 * vol / (4.0 * math.pi))


# --------------------------------------------------------------------------
# Rasterizado
# --------------------------------------------------------------------------
def _reflected(x, vol, h, L, opens):
    xs, vs = [x], [vol]
    band = 1.5 * h
    d = x.shape[1]
    for a in range(d):
        for wall in (0.0, L[a]):
            if wall > 0 and (a, -1) in opens:
                continue
            sel = xp.abs(x[:, a] - wall) < band
            if sel.any():
                xr = x[sel].copy(); xr[:, a] = 2 * wall - xr[:, a]
                xs.append(xr); vs.append(vol[sel])
    return xp.concatenate(xs), xp.concatenate(vs)


def rasterize(st, q):
    d, h = q["dim"], q["h"]
    cs = cell_shape(q)
    L = tuple(s * h for s in cs)
    x, v, vol = st["x"], st["v"], st["vol"]
    xr, vr = _reflected(x, vol, h, L, open_sides(q))
    phi_raw = p2g(xr, vr, h, off_cell(d), cs) / (h ** d)
    mom = []
    for a in range(d):
        fs = face_shape(cs, a); off = off_face(d, a)
        m = p2g(x, vol, h, off, fs)
        mv = p2g(x, vol * v[:, a], h, off, fs)
        mom.append((m, xp.where(m > 1e-12, mv / xp.maximum(m, 1e-12), 0.0)))
    return phi_raw, mom, particle_radius(vol, d)


# --------------------------------------------------------------------------
# Presion
# --------------------------------------------------------------------------
def _build_laplacian(beta, h, solid, opens, q=None):
    d = solid.ndim
    cs = solid.shape
    N = solid.size
    idx = xp.arange(N).reshape(cs)
    diag = xp.zeros(cs)
    rows, cols, vals = [], [], []
    for a in range(d):
        b = beta[a][_sl(d, a, slice(1, -1))] / (h * h)
        lo = _sl(d, a, slice(None, -1)); hi = _sl(d, a, slice(1, None))
        diag[lo] += b; diag[hi] += b
        rows += [idx[lo].ravel(), idx[hi].ravel()]
        cols += [idx[hi].ravel(), idx[lo].ravel()]
        vals += [-b.ravel(), -b.ravel()]
    rhs = xp.zeros(cs)
    for (a, side) in opens:
        bb = beta[a][_sl(d, a, side)] / (h * h)
        diag[_sl(d, a, side)] += bb
        if q is not None:
            rhs[_sl(d, a, side)] += bb * dirichlet_values(q, a, side)
    # celdas solidas: fila identidad (p = 0, desacoplada porque beta=0 en sus caras)
    diag = xp.where(solid, 1.0, diag)
    # celdas de fluido aisladas (todas las caras cerradas): fijarlas tambien
    diag = xp.where(diag <= 0, 1.0, diag)
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    A = sp.csr_matrix((xp.concatenate(vals), (xp.concatenate(rows), xp.concatenate(cols))), shape=(N, N))
    rhs[solid] = 0.0
    return A, rhs.ravel()


def _solve(A, b, x0, q):
    if HAVE_PYAMG:
        ml = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric", max_coarse=50)
        res = []
        x = ml.solve(b, x0=x0, tol=q["tol"], accel="cg", maxiter=q["maxiter"], residuals=res)
        return x, len(res)
    Minv = sp.diags(1.0 / xp.maximum(A.diagonal(), 1e-30))
    it = [0]
    def cb(_):
        it[0] += 1
    x, info = spla.cg(A, b, x0=x0, rtol=q["tol"], maxiter=q["maxiter"] * 10, M=Minv, callback=cb)
    return x, it[0]


def _pressure_pcg(beta, h, solid, opens, q, div, p0):
    """Poisson SPD sin matriz armada (stencil), CG con precondicionador Jacobi.
    Mismo sistema que _build_laplacian. Sirve en CPU y en GPU (xp)."""
    d = solid.ndim
    cs = solid.shape
    h2 = h * h
    bint = [beta[a][_sl(d, a, slice(1, -1))] / h2 for a in range(d)]
    diag = xp.zeros(cs)
    for a in range(d):
        diag[_sl(d, a, slice(None, -1))] += bint[a]
        diag[_sl(d, a, slice(1, None))] += bint[a]
    rhs = -div.copy()
    for (a, side) in opens:
        bb = beta[a][_sl(d, a, side)] / h2
        diag[_sl(d, a, side)] += bb
        rhs[_sl(d, a, side)] += bb * dirichlet_values(q, a, side)
    fixed = solid | (diag <= 0)
    diag = xp.where(fixed, 1.0, diag)
    rhs = xp.where(fixed, 0.0, rhs)
    if GPU:
        x0 = xp.where(fixed, 0.0, p0.reshape(cs))
        x, it = GK.pcg(diag, bint, rhs, x0, q["tol"], int(q.get("pcg_maxiter", 2000)))
        return x.ravel(), it
    inv = 1.0 / diag

    def A(v):
        out = diag * v
        for a in range(d):
            lo = _sl(d, a, slice(None, -1)); hi = _sl(d, a, slice(1, None))
            out[lo] -= bint[a] * v[hi]
            out[hi] -= bint[a] * v[lo]
        return out

    x = xp.where(fixed, 0.0, p0.reshape(cs))
    r = rhs - A(x)
    z = inv * r
    pdir = z.copy()
    rz = xp.vdot(r, z)
    bnorm = float(xp.sqrt(xp.vdot(rhs, rhs))) + 1e-30
    tol = q["tol"] * bnorm
    maxit = int(q.get("pcg_maxiter", 2000))
    it = 0
    check = 10
    while it < maxit:
        Ap = A(pdir)
        alpha = rz / xp.vdot(pdir, Ap)
        x += alpha * pdir
        r -= alpha * Ap
        it += 1
        if it % check == 0 and float(xp.sqrt(xp.vdot(r, r))) < tol:
            break
        z = inv * r
        rz_new = xp.vdot(r, z)
        pdir = z + (rz_new / rz) * pdir
        rz = rz_new
    return x.ravel(), it


def _closure(phis, phia, alpha, r_eff, du_mag, q, dt):
    rs, ra = q["rho_s"], q["rho_a"]
    gamma = max(q["gamma_fac"] * dt, 1e-12)
    D_strat = phis * phia * (phis * rs + phia * ra) / gamma
    r = xp.maximum(r_eff, 1e-6)
    D_stokes = 4.5 * q["mu_a"] * phis * phia / (r * r)
    D_L = alpha * D_strat + (1.0 - alpha) * D_stokes
    D_NL = (1.0 - alpha) * q["psi_NL"] * 0.375 * q["drag_cd"] * ra * phis * phia * du_mag / r
    D_VM = (1.0 - alpha) * q["psi_VM"] * phis * phia * ra / dt
    return D_L + D_NL, D_VM


# --------------------------------------------------------------------------
# Emisores y sumideros
# --------------------------------------------------------------------------
def emit(st, q, emitter, rng):
    """emitter: dict(x=(M,d), v=(M,d), vol=(M,)). Anade particulas del patron donde
    la fraccion actual de agua es baja; opcionalmente fuerza la velocidad dentro de su caja."""
    if emitter is None or emitter["x"].shape[0] == 0 or not q["emit_enable"]:
        return 0
    d, h = q["dim"], q["h"]
    cs = cell_shape(q)
    ex, ev, evol = emitter["x"], emitter["v"], emitter["vol"]
    spacing = float(evol.mean()) ** (1.0 / d)
    jit = ex + xp.asarray(rng.uniform(-0.25 * spacing, 0.25 * spacing, ex.shape))
    if st["x"].shape[0]:
        xr, vr = st["x"], st["vol"]
        phi = p2g(xr, vr, h, off_cell(d), cs) / (h ** d)
        phi_at = g2p(jit, phi, h, off_cell(d))
    else:
        phi_at = xp.zeros(ex.shape[0])
    sel = phi_at < q["emit_phi"]
    if st.get("solid") is not None and st["solid"].any():
        ci = tuple(xp.clip((jit[:, a] / h).astype(int), 0, cs[a] - 1) for a in range(d))
        sel &= ~st["solid"][ci]
    room = int(q["max_particles"] - st["x"].shape[0])
    k = xp.nonzero(sel)[0][:max(room, 0)]
    if q["emit_override_v"] and st["x"].shape[0]:
        lo = ex.min(axis=0) - 0.5 * spacing; hi = ex.max(axis=0) + 0.5 * spacing
        inside = xp.all((st["x"] >= lo) & (st["x"] <= hi), axis=1)
        st["v"][inside] = ev.mean(axis=0)
    if k.size:
        st["x"] = xp.concatenate([st["x"], jit[k]])
        st["v"] = xp.concatenate([st["v"], ev[k]])
        st["vol"] = xp.concatenate([st["vol"], evol[k]])
        st["vol0"] = xp.concatenate([st["vol0"], evol[k]])
        st["age"] = xp.concatenate([st["age"], xp.zeros(k.size)])
    return int(k.size)


def _keep(st, mask):
    for key in ("x", "v", "vol", "vol0", "age"):
        st[key] = st[key][mask]


def sink(st, q):
    """Borra el agua que sale por los lados abiertos: +X si sink_xmax y el techo si open_top."""
    if st["x"].shape[0] == 0:
        return 0
    kill = xp.zeros(st["x"].shape[0], dtype=bool)
    if q["sink_xmax"]:
        kill |= st["x"][:, 0] > q["nx"] * q["h"] - q["sink_width"] * q["h"]
    if q["open_top"]:
        kill |= st["x"][:, 1] > q["ny"] * q["h"] - 0.5 * q["h"]
    if kill.any():
        _keep(st, ~kill)
    return int(kill.sum())


def project_out_of_solids(st, q):
    sdf = st.get("sdf")
    if sdf is None or st["x"].shape[0] == 0:
        return
    d, h = q["dim"], q["h"]
    x = st["x"]
    margin = 0.1 * h
    phi = lerp(sdf, x, h, off_cell(d))
    bad = phi < margin
    if not bad.any():
        return
    xb = x[bad]
    g = xp.zeros_like(xb)
    for a in range(d):
        e = xp.zeros(d); e[a] = 0.5 * h
        g[:, a] = (lerp(sdf, xb + e, h, off_cell(d)) - lerp(sdf, xb - e, h, off_cell(d))) / h
    n = g / xp.maximum(xp.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    xb += (margin - phi[bad])[:, None] * n
    vb = st["v"][bad]
    vn = (vb * n).sum(axis=1)
    vb -= xp.minimum(vn, 0.0)[:, None] * n
    st["x"][bad] = xb
    st["v"][bad] = vb


# --------------------------------------------------------------------------
# Sub-paso
# --------------------------------------------------------------------------
def substep(st, q, dt, stats, emitter=None, rng=None):
    d, h = q["dim"], q["h"]
    cs = cell_shape(q)
    L = tuple(s * h for s in cs)
    rs, ra, g = q["rho_s"], q["rho_a"], q["gravity"]
    solid = st.get("solid")
    if solid is None:
        set_solid(st, q, None); solid = st["solid"]
    open_top = bool(q["open_top"])
    opens = open_sides(q)
    inflow, v_in = inflow_faces(q, emitter)
    rng = rng or np.random.default_rng(0)

    # ---- 0. emisores / sumideros -----------------------------------------
    stats["emitted"] = stats.get("emitted", 0) + emit(st, q, emitter, rng)
    stats["sunk"] = stats.get("sunk", 0) + sink(st, q)

    # ---- 1. advecion del aire ---------------------------------------------
    st["ua"] = advect_air(st["ua"], dt, h)

    # ---- 2. rasterizado ----------------------------------------------------
    phi_raw, mom, r_p = rasterize(st, q)
    # ---- 3. correccion -----------------------------------------------------
    phi = fraction_correction(phi_raw, q["phi_R"], int(q["corr_depth"]), solid, open_top)
    # ---- 4. clasificacion dispersa ----------------------------------------
    oc = off_cell(d)
    phi_at_p = g2p(st["x"], phi, h, oc)
    disp = (phi_at_p < q["phi_UR"]).astype(float)
    cnt = p2g(st["x"], disp, h, oc, cs)
    rsum = p2g(st["x"], disp * r_p, h, oc, cs)
    r_UR = xp.where(cnt > 1e-9, rsum / xp.maximum(cnt, 1e-9), h)
    alpha_c = xp.where(cnt > 1e-3, xp.minimum(phi / q["phi_UR"], 1.0), 1.0)
    r_eff_c = alpha_c * h + (1.0 - alpha_c) * q["psi_r"] * r_UR

    faces = []
    for a in range(d):
        m, us_old = mom[a]
        phis = xp.clip(cell_to_faces(phi, a), 0.0, 1.0)
        ua = st["ua"][a]
        us_old = xp.where(m > 1e-12, us_old, ua)
        f = dict(phis=phis, phia=1.0 - phis, alpha=cell_to_faces(alpha_c, a),
                 r_eff=cell_to_faces(r_eff_c, a), us_old=us_old, ua=ua.copy(),
                 closed=solid_faces(solid, a, opens))
        # ---- 6. fuerzas explicitas (gravedad en Y) ----
        f["us_star"] = us_old + (g * dt if a == 1 else 0.0)
        f["ua_star"] = ua + (g * dt if a == 1 else 0.0)
        f["dmag"] = xp.abs(f["ua_star"] - f["us_star"])
        faces.append(f)

    # ---- 5+7. cierre + proyeccion acoplada --------------------------------
    p = st["p"].ravel().copy()
    nit_total = 0
    for it in range(max(1, int(q["picard_iters"]))):
        coeffs = []
        for f in faces:
            phis, phia = f["phis"], f["phia"]
            D, Dvm = _closure(phis, phia, f["alpha"], f["r_eff"], f["dmag"], q, dt)
            D = D + Dvm
            ms = xp.maximum(phis, 1e-6) * rs / dt
            ma = xp.maximum(phia, 1e-6) * ra / dt
            du0 = f["ua_star"] - f["us_star"]
            cs_ = ms * f["us_star"] - Dvm * du0
            ca = ma * f["ua_star"] + Dvm * du0
            det = ms * ma + D * (ms + ma)
            Fst = (phis * ((ma + D) * cs_ + D * ca) + phia * (D * cs_ + (ms + D) * ca)) / det
            beta = (ma * phis * phis + ms * phia * phia + D * (phis + phia) ** 2) / det
            Fst[f["closed"]] = 0.0
            beta[f["closed"]] = 0.0
            ia = inflow[len(coeffs)]
            if ia is not None:
                Fst[ia] = v_in[len(coeffs)]
            coeffs.append(dict(D=D, ms=ms, ma=ma, cs=cs_, ca=ca, det=det, Fst=Fst, beta=beta))
        div = xp.zeros(cs)
        for a in range(d):
            F = coeffs[a]["Fst"]
            div += (F[_sl(d, a, slice(1, None))] - F[_sl(d, a, slice(None, -1))]) / h
        div[solid] = 0.0
        if GPU or q.get("pressure_solver", "amg") == "pcg" or not HAVE_SCIPY:
            p, nit = _pressure_pcg([c["beta"] for c in coeffs], h, solid, opens, q, div, p)
        else:
            A, rhs_bc = _build_laplacian([c["beta"] for c in coeffs], h, solid, opens, q)
            p, nit = _solve(A, -div.ravel() + rhs_bc, p, q)
        nit_total += nit
        P = p.reshape(cs)
        new = []
        for a in range(d):
            G = xp.zeros(face_shape(cs, a))
            G[_sl(d, a, slice(1, -1))] = (P[_sl(d, a, slice(1, None))] - P[_sl(d, a, slice(None, -1))]) / h
            for (oa, side) in opens:
                if oa == a:
                    G[_sl(d, a, side)] = (dirichlet_values(q, a, side) - P[_sl(d, a, side)]) / h
            c, f = coeffs[a], faces[a]
            bs = c["cs"] - f["phis"] * G
            ba = c["ca"] - f["phia"] * G
            us = ((c["ma"] + c["D"]) * bs + c["D"] * ba) / c["det"]
            ua = (c["D"] * bs + (c["ms"] + c["D"]) * ba) / c["det"]
            us[f["closed"]] = 0.0; ua[f["closed"]] = 0.0
            if inflow[a] is not None:
                us[inflow[a]] = v_in[a]; ua[inflow[a]] = v_in[a]
            new.append((us, ua))
            f["dmag"] = xp.abs(ua - us)
    st["ua"] = [ua for (_, ua) in new]
    st["p"] = P
    us_new = [us for (us, _) in new]

    # ---- 8. FLIP ---------------------------------------------------------
    x = st["x"]
    if x.shape[0]:
        pic = xp.stack([g2p(x, us_new[a], h, off_face(d, a)) for a in range(d)], axis=1)
        dflip = xp.stack([g2p(x, us_new[a] - faces[a]["us_old"], h, off_face(d, a)) for a in range(d)], axis=1)
        nu = q["flip"]
        st["v"] = nu * (st["v"] + dflip) + (1 - nu) * pic

        def gvel(xx):
            return xp.stack([g2p(xx, us_new[a], h, off_face(d, a)) for a in range(d)], axis=1)
        lo = 0.01 * h
        hi = xp.array([Lk - 0.01 * h for Lk in L])
        xm = xp.clip(x + 0.5 * dt * pic, lo, hi)
        xn = x + dt * gvel(xm)
        for a in range(d):
            below = xn[:, a] < lo; above = xn[:, a] > hi[a]
            st["v"][below & (st["v"][:, a] < 0), a] = 0
            st["v"][above & (st["v"][:, a] > 0), a] = 0
        st["x"] = xp.clip(xn, lo, hi)
        project_out_of_solids(st, q)
        st["age"] += dt

        # ---- splitting -----------------------------------------------------
        if q["split_enable"] and st["x"].shape[0] < q["max_particles"]:
            xn = st["x"]
            dua = xp.stack([g2p(xn, st["ua"][a], h, off_face(d, a)) - g2p(xn, us_new[a], h, off_face(d, a))
                            for a in range(d)], axis=1)
            rel = xp.linalg.norm(dua, axis=1)
            phi_p = g2p(xn, phi, h, oc)
            cand = ((phi_p < q["phi_UR"]) & (rel > q["split_speed"]) & (st["age"] > q["split_age"])
                    & (st["vol"] * 0.5 > q["split_minfrac"] * st["vol0"]))
            idx = xp.nonzero(cand)[0][: int(q["max_particles"] - xn.shape[0])]
            if idx.size:
                dirs = xp.asarray(rng.normal(size=(int(idx.size), d)))
                dirs /= xp.maximum(xp.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
                off = dirs * (0.5 * particle_radius(st["vol"][idx], d))[:, None]
                st["vol"][idx] *= 0.5
                st["age"][idx] = 0.0
                newx = xp.clip(st["x"][idx] + off, lo, hi)
                st["x"][idx] = xp.clip(st["x"][idx] - off, lo, hi)
                st["x"] = xp.concatenate([st["x"], newx])
                st["v"] = xp.concatenate([st["v"], st["v"][idx]])
                st["vol"] = xp.concatenate([st["vol"], st["vol"][idx]])
                st["vol0"] = xp.concatenate([st["vol0"], st["vol0"][idx]])
                st["age"] = xp.concatenate([st["age"], xp.zeros(idx.size)])
                stats["splits"] = stats.get("splits", 0) + int(idx.size)

    st["phi"] = phi
    st["alpha"] = alpha_c
    st["time"] += dt
    stats["cg_iters"] = stats.get("cg_iters", 0) + nit_total
    return st


def step(st, params, frame_dt, emitter=None):
    """Avanza un frame con sub-pasos CFL. Devuelve (estado, estadisticas)."""
    q = merged_params(params)
    h = q["h"]
    set_backend(q.get("device", "cpu"), q.get("gpu_id", 0))
    if "solid" not in st:
        set_solid(st, q, None)
    st = state_to(st, to_dev)
    if emitter is not None:
        emitter = {k: to_dev(v) for k, v in emitter.items()}
    rng = np.random.default_rng(int(q["seed"]) * 100003 + int(round(st["time"] * 1000)))
    t = 0.0
    stats = dict(substeps=0)
    while t < frame_dt - 1e-9:
        vmax = 1e-6
        if st["v"].size:
            vmax = max(vmax, float(xp.abs(st["v"]).max()))
        for u in st["ua"]:
            vmax = max(vmax, float(xp.abs(u).max()))
        if emitter is not None and emitter["v"].size:
            vmax = max(vmax, float(xp.abs(emitter["v"]).max()))
        dt = min(frame_dt - t, q["cfl"] * h / vmax)
        if q["max_substeps"] - stats["substeps"] <= 1:
            dt = frame_dt - t
        substep(st, q, dt, stats, emitter, rng)
        t += dt
        stats["substeps"] += 1
    stats["n_particles"] = int(st["x"].shape[0])
    stats["water_volume"] = float(st["vol"].sum())
    stats["device"] = "gpu" if GPU else "cpu"
    st = state_to(st, to_host)
    set_backend("cpu")       # el resto (Houdini, pruebas) trabaja con NumPy
    return st, stats


# --------------------------------------------------------------------------
# Utilidades para pruebas fuera de Houdini
# --------------------------------------------------------------------------
def box_particles(lo, hi, h, ppc=4, jitter=0.0, seed=0):
    d = len(lo)
    n = int(round(ppc ** (1.0 / d)))
    s = h / n
    axes = [np.arange(lo[a] + 0.5 * s, hi[a], s) for a in range(d)]
    P = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    if jitter:
        P += np.random.default_rng(seed).uniform(-jitter * s, jitter * s, P.shape)
    return P, np.full(P.shape[0], s ** d)


def sdf_boxes(q, boxes):
    """SDF (aprox.) de una union de cajas [(lo, hi), ...] en centros de celda."""
    d = q["dim"]; cs = cell_shape(q); h = q["h"]
    X = to_host(node_positions(cs, h, off_cell(d)))
    out = np.full(X.shape[0], np.inf)
    for lo, hi in boxes:
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        c = 0.5 * (lo + hi); e = 0.5 * (hi - lo)
        qd = np.abs(X - c) - e
        outside = np.linalg.norm(np.maximum(qd, 0), axis=1)
        inside = np.minimum(qd.max(axis=1), 0)
        out = np.minimum(out, outside + inside)
    return out.reshape(cs)

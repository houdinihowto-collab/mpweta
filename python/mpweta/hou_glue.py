"""
mpweta.hou_glue  --  puente entre Houdini (Python SOP dentro de un Solver SOP) y mpweta.solver

Entradas del Python SOP (dentro del Solver SOP):
  0: Prev_Frame  -> estado (o la fuente inicial en el primer frame)
  1: Input_2     -> obstaculo: un volumen SDF (VDB o volumen Houdini, negativo dentro). Opcional.
  2: Input_3     -> emisor: puntos con P, v y vol (patron que se rellena). Opcional.

Estado guardado en la geometria del Solver SOP:
  * puntos  : P, v, vol, vol0, age  (+ pscale, speed, disp para ver)
  * detail  : mp_ua_0..2, mp_p, mp_dim, mp_nx, mp_ny, mp_nz, mp_h, mp_time, mp_init, mp_stats
  * prims   : volumenes "phi", "alpha", "air_speed", "solid" (solo visualizacion)
"""
import time
import numpy as np
import hou

from . import solver as S

PARAM_KEYS = list(S.DEFAULTS.keys())
_SDF_CACHE = {}


def read_params(ctrl):
    q = {}
    for k in PARAM_KEYS:
        parm = ctrl.parm(k)
        if parm is not None:
            q[k] = parm.eval()
    return S.merged_params(q)


def _pt_array(geo, name, n, size):
    if geo.findPointAttrib(name) is None:
        return None
    a = np.frombuffer(geo.pointFloatAttribValuesAsString(name), dtype=np.float32).astype(np.float64)
    return a.reshape(n, size) if size > 1 else a


def _detail(geo, name, default=None):
    return default if geo.findGlobalAttrib(name) is None else geo.attribValue(name)


# --------------------------------------------------------------------------
# Obstaculo y emisor
# --------------------------------------------------------------------------
def _input_geo(node, i):
    ins = node.inputs()
    if len(ins) <= i or ins[i] is None:
        return None
    g = ins[i].geometry()
    return g if g is not None and (len(g.iterPrims()) or len(g.iterPoints())) else None


def sample_sdf(geo, q, force=False):
    if geo is None:
        return None
    prims = [p for p in geo.iterPrims() if isinstance(p, (hou.Volume, hou.VDB))]
    if not prims:
        return None
    prim = prims[0]
    bb = geo.boundingBox()
    key = (q["dim"], q["nx"], q["ny"], q["nz"], round(q["h"], 9),
           tuple(round(v, 6) for v in (bb.minvec()[0], bb.minvec()[1], bb.minvec()[2],
                                       bb.maxvec()[0], bb.maxvec()[1], bb.maxvec()[2])),
           len(prims))
    if not force and key in _SDF_CACHE:
        return _SDF_CACHE[key]
    d, h = q["dim"], q["h"]
    cs = S.cell_shape(q)
    X = S.node_positions(cs, h, S.off_cell(d))
    out = np.empty(X.shape[0])
    v = hou.Vector3()
    if d == 2:
        for i in range(X.shape[0]):
            out[i] = prim.sample(hou.Vector3(X[i, 0], X[i, 1], 0.0))
    else:
        for i in range(X.shape[0]):
            out[i] = prim.sample(hou.Vector3(X[i, 0], X[i, 1], X[i, 2]))
    out = out.reshape(cs)
    _SDF_CACHE.clear()
    _SDF_CACHE[key] = out
    return out


def read_emitter(geo, d):
    if geo is None or not len(geo.iterPoints()):
        return None
    n = len(geo.iterPoints())
    P = _pt_array(geo, "P", n, 3)[:, :d]
    v = _pt_array(geo, "v", n, 3)
    v = np.zeros((n, d)) if v is None else v[:, :d]
    vol = _pt_array(geo, "vol", n, 1)
    if vol is None:
        raise hou.NodeError("El emisor necesita el atributo de punto 'vol'.")
    return dict(x=P, v=v, vol=vol)


# --------------------------------------------------------------------------
# Estado <-> geometria
# --------------------------------------------------------------------------
def read_state(geo, q):
    if len(geo.iterPrims()):
        geo.deletePrims(list(geo.iterPrims()), keep_points=False)
    d = q["dim"]
    n = len(geo.iterPoints())
    P = _pt_array(geo, "P", n, 3)[:, :d] if n else np.zeros((0, d))
    init = _detail(geo, "mp_init", 0)
    same = (_detail(geo, "mp_dim", -1) == d and _detail(geo, "mp_nx", -1) == q["nx"]
            and _detail(geo, "mp_ny", -1) == q["ny"] and _detail(geo, "mp_nz", -1) == q["nz"]
            and abs(_detail(geo, "mp_h", -1.0) - q["h"]) < 1e-6 * max(q["h"], 1e-6))
    if not init or not same:
        vol = _pt_array(geo, "vol", n, 1) if n else np.zeros(0)
        if vol is None:
            vol = np.full(n, q["h"] ** d / max(float(q["init_ppc"]), 1.0))
        v = _pt_array(geo, "v", n, 3) if n else None
        st = S.new_state(P, vol, None if v is None else v[:, :d], q)
        return st, True
    cs = S.cell_shape(q)
    st = dict(
        x=P,
        v=_pt_array(geo, "v", n, 3)[:, :d] if n else np.zeros((0, d)),
        vol=_pt_array(geo, "vol", n, 1) if n else np.zeros(0),
        vol0=_pt_array(geo, "vol0", n, 1) if n else np.zeros(0),
        age=_pt_array(geo, "age", n, 1) if n else np.zeros(0),
        ua=[np.asarray(_detail(geo, "mp_ua_%d" % a), float).reshape(S.face_shape(cs, a)) for a in range(d)],
        p=np.asarray(_detail(geo, "mp_p"), float).reshape(cs),
        time=float(_detail(geo, "mp_time", 0.0)),
    )
    return st, False


def _set_pt(geo, name, arr, size):
    if geo.findPointAttrib(name) is None:
        geo.addAttrib(hou.attribType.Point, name, (0.0,) * size if size > 1 else 0.0)
    geo.setPointFloatAttribValuesFromString(name, np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def _set_detail(geo, name, value, kind="float"):
    if geo.findGlobalAttrib(name) is None:
        if kind == "farray":
            geo.addArrayAttrib(hou.attribType.Global, name, hou.attribData.Float, 1)
        elif kind == "int":
            geo.addAttrib(hou.attribType.Global, name, 0)
        elif kind == "str":
            geo.addAttrib(hou.attribType.Global, name, "")
        else:
            geo.addAttrib(hou.attribType.Global, name, 0.0)
    geo.setGlobalAttribValue(name, value)


def _to_houdini_order(field):
    # Houdini: x es el indice mas rapido -> invertir los ejes antes de aplanar
    return np.ascontiguousarray(np.transpose(field, tuple(reversed(range(field.ndim)))), dtype=np.float32)


def write_state(geo, st, q, stats, viz=True):
    geo.clear()
    d = q["dim"]
    n = st["x"].shape[0]
    if n:
        geo.createPoints([hou.Vector3()] * n)
        P3 = np.zeros((n, 3)); P3[:, :d] = st["x"]
        V3 = np.zeros((n, 3)); V3[:, :d] = st["v"]
        _set_pt(geo, "P", P3, 3)
        _set_pt(geo, "v", V3, 3)
        _set_pt(geo, "vol", st["vol"], 1)
        _set_pt(geo, "vol0", st["vol0"], 1)
        _set_pt(geo, "age", st["age"], 1)
        _set_pt(geo, "pscale", S.particle_radius(st["vol"], d), 1)
        _set_pt(geo, "speed", np.linalg.norm(st["v"], axis=1), 1)
        if "phi" in st:
            phi_p = S.g2p(st["x"], st["phi"], q["h"], S.off_cell(d))
            _set_pt(geo, "disp", (phi_p < q["phi_UR"]).astype(np.float32), 1)

    _set_detail(geo, "mp_init", 1, "int")
    for k in ("dim", "nx", "ny", "nz"):
        _set_detail(geo, "mp_" + k, int(q[k]), "int")
    _set_detail(geo, "mp_h", float(q["h"]))
    _set_detail(geo, "mp_time", float(st["time"]))
    for a in range(d):
        _set_detail(geo, "mp_ua_%d" % a, st["ua"][a].ravel().tolist(), "farray")
    _set_detail(geo, "mp_p", st["p"].ravel().tolist(), "farray")
    _set_detail(geo, "mp_stats", repr(stats), "str")

    if viz and "phi" in st:
        h = q["h"]; cs = S.cell_shape(q)
        if d == 2:
            res = (cs[0], cs[1], 1)
            bbox = hou.BoundingBox(0.0, 0.0, -0.5 * h, cs[0] * h, cs[1] * h, 0.5 * h)
        else:
            res = cs
            bbox = hou.BoundingBox(0.0, 0.0, 0.0, cs[0] * h, cs[1] * h, cs[2] * h)
        if geo.findPrimAttrib("name") is None:
            geo.addAttrib(hou.attribType.Prim, "name", "")
        speed2 = np.zeros(cs)
        for a in range(d):
            u = st["ua"][a]
            uc = 0.5 * (u[S._sl(d, a, slice(1, None))] + u[S._sl(d, a, slice(None, -1))])
            speed2 += uc * uc
        fields = [("phi", st["phi"]), ("alpha", st["alpha"]), ("air_speed", np.sqrt(speed2))]
        if st.get("sdf") is not None:
            fields.append(("solid", st["solid"].astype(float)))
        for name, field in fields:
            vol = geo.createVolume(res[0], res[1], res[2], bbox)
            vol.setAllVoxelsFromString(_to_houdini_order(field).tobytes())
            vol.setAttribValue("name", name)


def cook(node, ctrl_rel="../../../../MPWETA_CTRL"):
    ctrl = node.node(ctrl_rel)
    if ctrl is None:
        raise hou.NodeError("No encuentro el null de control: " + ctrl_rel)
    q = read_params(ctrl)
    geo = node.geometry()
    st, fresh = read_state(geo, q)
    animated = bool(ctrl.parm("solid_animated").eval()) if ctrl.parm("solid_animated") else False
    S.set_solid(st, q, sample_sdf(_input_geo(node, 1), q, force=animated))
    emitter = read_emitter(_input_geo(node, 2), q["dim"])
    t0 = time.time()
    S.set_backend("cpu")
    if fresh:
        phi_raw, _, _ = S.rasterize(st, q)
        st["phi"] = S.fraction_correction(phi_raw, q["phi_R"], int(q["corr_depth"]), st["solid"], bool(q["open_top"]))
        st["alpha"] = np.ones_like(st["phi"])
        stats = dict(init=True, n_particles=int(st["x"].shape[0]))
    else:
        st, stats = S.step(st, q, 1.0 / hou.fps(), emitter=emitter)
    stats["cook_s"] = round(time.time() - t0, 3)
    viz = bool(ctrl.parm("viz_volumes").eval()) if ctrl.parm("viz_volumes") else True
    write_state(geo, st, q, stats, viz=viz)

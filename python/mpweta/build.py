"""
mpweta.build  --  crea en /obj una red lista para usar con el solver mpweta.

    import mpweta.build as B
    B.build("MPWETA_CASCADE_2D", preset="cascade2d")

Presets: "dam2d", "cascade2d", "dam3d", "cascade3d".
Todo lo que no es el paso del solver se hace con nodos nativos:
  fuente      : Grid (2D) o Box + Points from Volume (3D) -> Point Jitter -> Attribute Create vol
  obstaculos  : Box SOPs -> Merge -> VDB from Polygons (SDF)
  emisor      : Grid (2D) o Box + Points from Volume (3D) -> Attribute Create v, vol
  solver      : Solver SOP (Python SOP dentro) -> Blast -> Color -> OUT_PARTICLES / OUT_VOLUMES
"""
import hou

from . import solver as S

CTRL = "MPWETA_CTRL"

GROUPS = [
    ("Malla", [("dim", "int", "Dimension (2 o 3)"), ("nx", "int", "Celdas X"), ("ny", "int", "Celdas Y"),
               ("nz", "int", "Celdas Z (solo 3D)"), ("h", "float", "Tamano de celda h (m)"),
               ("open_top", "toggle", "Techo abierto (el aire sale)")]),
    ("Fisica", [("rho_s", "float", "Densidad agua"), ("rho_a", "float", "Densidad aire"),
                ("mu_a", "float", "Viscosidad aire"), ("gravity", "float", "Gravedad Y")]),
    ("Cierre", [("phi_R", "float", "phi_R (correccion)"), ("phi_UR", "float", "phi_UR (disperso)"),
                ("gamma_fac", "float", "gamma / dt (estratificado)"), ("psi_r", "float", "psi_r radio efectivo"),
                ("psi_NL", "float", "psi_NL drag cuadratico"), ("psi_VM", "float", "psi_VM masa virtual"),
                ("drag_cd", "float", "Cd"), ("corr_depth", "int", "Profundidad correccion (celdas)")]),
    ("Solver", [("device", "menu:cpu|CPU (NumPy/Numba/PyAMG);gpu|GPU (CuPy/CUDA)", "Dispositivo"),
                ("gpu_id", "int", "GPU (indice CUDA; 0 = RTX 5090)"),
                ("pressure_solver", "menu:pcg|PCG sin matriz (rapido);amg|AMG (PyAMG - solo CPU)", "Solver de presion"),
                ("flip", "float", "FLIP nu"), ("cfl", "float", "CFL"), ("max_substeps", "int", "Max. substeps"),
                ("picard_iters", "int", "Iteraciones Picard"), ("tol", "float", "Tolerancia CG"),
                ("maxiter", "int", "Max. iter CG")]),
    ("Splitting", [("split_enable", "toggle", "Partir particulas"), ("split_speed", "float", "Velocidad relativa minima"),
                   ("split_age", "float", "Edad minima (s)"), ("split_minfrac", "float", "Volumen minimo (fraccion)"),
                   ("max_particles", "int", "Max. particulas"), ("seed", "int", "Semilla")]),
    ("Emisor_Sumidero", [("emit_enable", "toggle", "Emisor activo"), ("emit_phi", "float", "Rellenar donde phi <"),
                         ("emit_override_v", "toggle", "Forzar velocidad dentro del emisor"),
                         ("sink_xmax", "toggle", "Sumidero en pared +X"), ("sink_width", "int", "Ancho sumidero (celdas)"),
                         ("solid_animated", "toggle", "Obstaculo animado (re-muestrear cada frame)")]),
    ("Fuente", [("init_ppc", "int", "Particulas por celda"), ("src_on", "toggle", "Columna inicial"),
                ("src_x", "float", "Columna X min"), ("src_y", "float", "Columna Y min"), ("src_z", "float", "Columna Z min"),
                ("src_w", "float", "Ancho X"), ("src_hgt", "float", "Alto Y"), ("src_d", "float", "Fondo Z")]),
    ("Dev", [("dev_reload", "toggle", "Recargar modulos Python en cada cook"),
             ("viz_volumes", "toggle", "Escribir volumenes phi/alpha/air_speed/solid")]),
]

EXTRA_DEFAULTS = dict(device="gpu", pressure_solver="pcg", solid_animated=0, src_on=1, src_x=0.02, src_y=0.0, src_z=0.0, src_w=1.2, src_hgt=2.0,
                      src_d=1.0, dev_reload=1, viz_volumes=1)

PRESETS = {
    "dam2d": dict(params=dict(dim=2, nx=160, ny=120, h=0.025, src_w=1.2, src_hgt=2.0),
                  obstacles=[], emitter=None),
    "cascade2d": dict(params=dict(dim=2, nx=160, ny=120, h=0.025, src_on=0, sink_xmax=1),
                      obstacles=[((-0.5, -0.5, -0.5), (1.6, 1.8, 0.5)), ((2.6, -0.5, -0.5), (3.0, 0.35, 0.5))],
                      emitter=dict(lo=(0.0, 1.82, 0.0), hi=(0.4, 2.2, 0.0), v=(1.8, 0.0, 0.0))),
    "dam3d": dict(params=dict(dim=3, nx=48, ny=32, nz=24, h=0.05, init_ppc=8, src_w=0.8, src_hgt=1.2, src_d=1.2,
                              max_substeps=12),
                  obstacles=[((1.5, -0.5, 0.4), (1.7, 0.5, 0.8))], emitter=None),
    "cascade3d": dict(params=dict(dim=3, nx=64, ny=40, nz=24, h=0.05, init_ppc=8, src_on=0, sink_xmax=1,
                                  max_substeps=12),
                      obstacles=[((-0.5, -0.5, -0.5), (1.2, 1.3, 1.7)), ((2.0, -0.5, 0.45), (2.3, 0.3, 0.75))],
                      emitter=dict(lo=(0.0, 1.32, 0.3), hi=(0.3, 1.6, 0.9), v=(1.8, 0.0, 0.0))),
    # Avion que suelta agua: emisor que se mueve en X y solo emite entre f0 y f1
    "waterbomb2d": dict(params=dict(dim=2, nx=256, ny=128, h=0.03, src_on=0, emit_override_v=0, sink_xmax=1),
                        obstacles=[((3.6, -0.5, -0.5), (3.9, 0.8, 0.5)), ((5.0, -0.5, -0.5), (5.2, 1.0, 0.5))],
                        emitter=dict(lo=(0.0, 3.2, 0.0), hi=(0.4, 3.45, 0.0), v=(3.0, -0.5, 0.0),
                                     move=dict(x0=0.3, speed=3.0, f0=6, f1=34))),
    "waterbomb3d": dict(params=dict(dim=3, nx=80, ny=40, nz=32, h=0.06, init_ppc=8, src_on=0, emit_override_v=0,
                                    sink_xmax=1, max_substeps=12),
                        obstacles=[((2.8, -0.5, 0.6), (3.1, 0.7, 0.9)), ((3.6, -0.5, 1.1), (3.8, 0.9, 1.3))],
                        emitter=dict(lo=(0.0, 1.95, 0.8), hi=(0.3, 2.15, 1.1), v=(3.0, -1.0, 0.0),
                                     move=dict(x0=0.3, speed=3.0, f0=6, f1=26))),
}

PY_CODE = '''# Paso del solver multifase (Wretborn, Stomakhin & Batty 2026).
# El codigo vive en W:/Multiphase_Weta/python/mpweta ; este nodo solo lo llama.
# Entradas: 0 Prev_Frame (estado), 1 obstaculo SDF, 2 emisor.
import sys, importlib
for d in ("W:/Multiphase_Weta/pylibs", "W:/Multiphase_Weta/python"):
    if d not in sys.path:
        sys.path.insert(0, d)
import mpweta.solver, mpweta.hou_glue
node = hou.pwd()
ctrl = node.node("../../../../MPWETA_CTRL")
if ctrl is not None and ctrl.evalParm("dev_reload"):
    importlib.reload(mpweta.solver)
    importlib.reload(mpweta.hou_glue)
mpweta.hou_glue.cook(node)
'''


def _ctrl(geo, values):
    ctrl = geo.createNode("null", CTRL)
    ptg = ctrl.parmTemplateGroup()
    for gname, items in GROUPS:
        f = hou.FolderParmTemplate(gname.lower(), gname.replace("_", " / "))
        for name, kind, label in items:
            val = values.get(name, S.DEFAULTS.get(name, EXTRA_DEFAULTS.get(name, 0)))
            if kind.startswith("menu:"):
                items = [it.split("|") for it in kind[5:].split(";")]
                t = hou.StringParmTemplate(name, label, 1, default_value=(str(val),),
                                           menu_items=[i[0] for i in items], menu_labels=[i[1] for i in items])
            elif kind == "int":
                t = hou.IntParmTemplate(name, label, 1, default_value=(int(val),))
            elif kind == "toggle":
                t = hou.ToggleParmTemplate(name, label, default_value=bool(val))
            else:
                t = hou.FloatParmTemplate(name, label, 1, default_value=(float(val),))
            f.addParmTemplate(t)
        ptg.append(f)
    ctrl.setParmTemplateGroup(ptg)
    return ctrl


def _ch(name):
    return 'ch("../%s/%s")' % (CTRL, name)


def _points_box(geo, name, lo_expr, size_expr, dim, spacing_expr, center_inside=True):
    """Puntos regulares con nodos nativos. 2D: Grid XY. 3D: Box + Points from Volume."""
    if dim == 2:
        g = geo.createNode("grid", name)
        g.parm("orient").set("xy"); g.parm("type").set("poly")
        g.parm("cols").setExpression("max(2, round((%s)/%s))" % (size_expr[0], spacing_expr))
        g.parm("rows").setExpression("max(2, round((%s)/%s))" % (size_expr[1], spacing_expr))
        g.parm("sizex").setExpression('(ch("cols")-1)*%s' % spacing_expr)
        g.parm("sizey").setExpression('(ch("rows")-1)*%s' % spacing_expr)
        g.parm("tx").setExpression('(%s)+0.5*%s+0.5*ch("sizex")' % (lo_expr[0], spacing_expr))
        g.parm("ty").setExpression('(%s)+0.5*%s+0.5*ch("sizey")' % (lo_expr[1], spacing_expr))
        k = geo.createNode("add", name + "_pts"); k.setInput(0, g)
        k.parm("keep").set(1); k.parm("remove").set(0)
        return k
    b = geo.createNode("box", name)
    for i, c in enumerate("xyz"):
        b.parm("size" + c).setExpression(size_expr[i])
        b.parm("t" + c).setExpression("(%s)+0.5*(%s)" % (lo_expr[i], size_expr[i]))
    pv = geo.createNode("pointsfromvolume", name + "_pts"); pv.setInput(0, b)
    pv.parm("particlesep").setExpression(spacing_expr)
    pv.parm("jitterscale").set(0)
    return pv


def build(name="MPWETA_DAM_2D", preset="dam2d", replace=False):
    pr = PRESETS[preset]
    vals = dict(S.DEFAULTS); vals.update(EXTRA_DEFAULTS); vals.update(pr["params"])
    dim = int(vals["dim"])
    obj = hou.node("/obj")
    old = obj.node(name)
    if old is not None:
        if not replace:
            raise hou.OperationFailed("Ya existe /obj/%s" % name)
        old.destroy()
    geo = obj.createNode("geo", name)
    geo.setDisplayFlag(False)       # que el viewport no cocine la sim mientras se construye
    for c in geo.children():
        c.destroy()
    _ctrl(geo, vals)
    spacing = '(%s/pow(%s, 1/%s))' % (_ch("h"), _ch("init_ppc"), _ch("dim"))

    # ---- fuente inicial ----------------------------------------------------
    src = _points_box(geo, "SRC_column",
                      (_ch("src_x"), _ch("src_y"), _ch("src_z")),
                      (_ch("src_w"), _ch("src_hgt"), _ch("src_d")), dim, spacing)
    jit = geo.createNode("pointjitter", "src_jitter"); jit.setInput(0, src)
    jit.parm("scale").setExpression("0.3*" + spacing)
    if dim == 2:
        jit.parm("axisscalez").set(0)
    vol = geo.createNode("attribcreate", "src_vol"); vol.setInput(0, jit)
    vol.parm("name1").set("vol"); vol.parm("class1").set("point")
    vol.parm("value1v1").setExpression("pow(%s, %s)" % (spacing, _ch("dim")))
    sw = geo.createNode("switch", "src_on"); sw.setInput(0, geo.createNode("null", "src_empty")); sw.setInput(1, vol)
    sw.parm("input").setExpression(_ch("src_on"))

    # ---- obstaculos --------------------------------------------------------
    solid_in = None
    if pr["obstacles"]:
        merge = geo.createNode("merge", "OBSTACLES")
        for i, (lo, hi) in enumerate(pr["obstacles"]):
            b = geo.createNode("box", "obstacle_%d" % (i + 1))
            for a, c in enumerate("xyz"):
                b.parm("size" + c).set(hi[a] - lo[a]); b.parm("t" + c).set(0.5 * (hi[a] + lo[a]))
            merge.setInput(i, b)
        sdf = geo.createNode("vdbfrompolygons", "obstacle_sdf"); sdf.setInput(0, merge)
        sdf.parm("voxelsize").setExpression("0.5*" + _ch("h"))
        sdf.parm("exteriorbandvoxels").set(6); sdf.parm("interiorbandvoxels").set(6)
        sdf.parm("fillinterior").set(1)
        solid_in = sdf

    # ---- emisor --------------------------------------------------------------
    emit_in = None
    em = pr["emitter"]
    if em:
        lo, hi = em["lo"], em["hi"]
        size = tuple("%g" % max(hi[a] - lo[a], 0.0) for a in range(3))
        lo_expr = ["%g" % v for v in lo]
        mv = em.get("move")
        if mv:
            # la caja avanza en X: x0 en el frame f0, a 'speed' m/s
            lo_expr[0] = "(%g + %g*($T - %g/$FPS))" % (mv["x0"], mv["speed"], mv["f0"])
        e = _points_box(geo, "EMITTER", tuple(lo_expr), size, dim, spacing)
        ea = geo.createNode("attribcreate", "emitter_attrs"); ea.setInput(0, e)
        ea.parm("numattr").set(2)
        ea.parm("name1").set("vol"); ea.parm("class1").set("point")
        ea.parm("value1v1").setExpression("pow(%s, %s)" % (spacing, _ch("dim")))
        ea.parm("name2").set("v"); ea.parm("class2").set("point"); ea.parm("type2").set("float")
        ea.parm("size2").set(3)
        for i in range(3):
            ea.parm("value2v%d" % (i + 1)).set(em["v"][i])
        emit_in = ea

    ctrl = geo.node(CTRL)
    if em and em.get("move"):
        mv = em["move"]
        ctrl.parm("emit_enable").setExpression("$F >= %d && $F <= %d" % (mv["f0"], mv["f1"]))

    # ---- solver ----------------------------------------------------------------
    solver = geo.createNode("solver", "MPWETA_SOLVER")
    solver.setInput(0, sw)
    if solid_in is not None:
        solver.setInput(1, solid_in)
    if emit_in is not None:
        solver.setInput(2, emit_in)
    solver.parm("startframe").set(1)
    s = solver.node("d/s")
    py = s.createNode("python", "mpweta_step")
    py.setInput(0, s.node("Prev_Frame"))
    py.setInput(1, s.node("Input_2"))
    py.setInput(2, s.node("Input_3"))
    s.node("OUT").setInput(0, py)
    py.parm("python").set(PY_CODE)
    s.layoutChildren()

    cache = geo.createNode("filecache::2.0", "MPWETA_CACHE"); cache.setInput(0, solver)
    cache.parm("basedir").set("W:/Multiphase_Weta/cache/sim")
    cache.parm("basename").set(name)
    cache.parm("timedependent").set(1)
    cache.parm("loadfromdisk").set(0)
    parts = geo.createNode("blast", "particles_only"); parts.setInput(0, cache)
    parts.parm("group").set("*"); parts.parm("grouptype").set("prims")
    col = geo.createNode("color", "color_by_speed"); col.setInput(0, parts)
    col.parm("class").set(2); col.parm("colortype").set(3); col.parm("rampattribute").set("speed")
    col.parm("ramprange1").set(0); col.parm("ramprange2").set(6)
    outp = geo.createNode("null", "OUT_PARTICLES"); outp.setInput(0, col)
    vols = geo.createNode("blast", "volumes_only"); vols.setInput(0, cache)
    vols.parm("group").set("@name=phi,alpha,air_speed,solid"); vols.parm("grouptype").set("prims")
    vols.parm("negate").set(1)
    outv = geo.createNode("null", "OUT_VOLUMES"); outv.setInput(0, vols)
    outp.setDisplayFlag(True); outp.setRenderFlag(True)
    if dim == 3:
        _render_prep(geo, cache, spacing, bool(pr["obstacles"]))
    geo.layoutChildren()
    return geo


def _render_prep(geo, cache, spacing, has_obstacles):
    """3D: separa agua densa (superficie) y spray (puntos) con nodos nativos."""
    parts = geo.node("particles_only")
    dense = geo.createNode("blast", "dense_only"); dense.setInput(0, parts)
    dense.parm("group").set("@disp>0.5"); dense.parm("grouptype").set("points")
    spray = geo.createNode("blast", "spray_only"); spray.setInput(0, parts)
    spray.parm("group").set("@disp>0.5"); spray.parm("grouptype").set("points"); spray.parm("negate").set(1)
    surf = geo.createNode("particlefluidsurface::3.0", "water_surface"); surf.setInput(0, dense)
    surf.parm("particlesep").setExpression(spacing)
    geo.createNode("null", "OUT_SURFACE").setInput(0, surf)
    # gotas mas finas que el radio de la particula (Attribute Adjust Float: pscale * 0.4)
    adj = geo.createNode("attribadjustfloat", "spray_finer"); adj.setInput(0, spray)
    adj.parm("attrib").set("pscale"); adj.parm("operation").set("mult")
    adj.parm("valuetype").set(0); adj.parm("singlevalue").set(0.4)
    geo.createNode("null", "OUT_SPRAY").setInput(0, adj)
    # suelo para el render (Grid) + obstaculos
    ctrl = geo.node(CTRL)
    ground = geo.createNode("grid", "render_ground")
    ground.parm("sizex").setExpression('%s*%s*4' % (_ch("nx"), _ch("h")))
    ground.parm("sizey").setExpression('%s*%s*4' % (_ch("nz"), _ch("h")))
    ground.parm("tx").setExpression('%s*%s*0.5' % (_ch("nx"), _ch("h")))
    ground.parm("tz").setExpression('%s*%s*0.5' % (_ch("nz"), _ch("h")))
    ground.parm("ty").set(-0.001)
    gm = geo.createNode("merge", "render_set"); gm.setInput(0, ground)
    if has_obstacles:
        gm.setInput(1, geo.node("OBSTACLES"))
    geo.createNode("null", "OUT_OBSTACLES").setInput(0, gm)


MAT_VALUES = {
    "water": dict(base=0.0, specular=1.0, specular_roughness=0.02, transmission=1.0, specular_IOR=1.33),
    "spray": dict(base=0.9, specular=0.3, specular_roughness=0.3, subsurface=0.0),
    "rock": dict(base=0.35, specular=0.2, specular_roughness=0.7),
}


def build_render(geo_name, res=(1280, 720), spp=32, frame=None):
    """Red de Solaris para renderizar en Karma una red 3D creada con build()."""
    geo = hou.node("/obj/" + geo_name)
    ctrl = geo.node(CTRL)
    h = ctrl.evalParm("h")
    L = (ctrl.evalParm("nx") * h, ctrl.evalParm("ny") * h, ctrl.evalParm("nz") * h)
    obj = hou.node("/obj")
    lop_name = geo_name + "_RENDER"
    if obj.node(lop_name):
        obj.node(lop_name).destroy()
    net = obj.createNode("lopnet", lop_name)
    inp = []
    for out, prim in (("OUT_SURFACE", "/fx/water"), ("OUT_SPRAY", "/fx/spray"), ("OUT_OBSTACLES", "/fx/rocks")):
        if geo.node(out) is None:
            continue
        si = net.createNode("sopimport", "import_" + prim.split("/")[-1])
        si.parm("soppath").set(geo.node(out).path())
        si.parm("primpath").set(prim)
        si.parm("enable_pathprefix").set(1)
        si.parm("pathprefix").set(prim)
        inp.append(si)
    mrg = net.createNode("merge", "merge_fx")
    for i, n in enumerate(inp):
        mrg.setInput(i, n)
    ml = net.createNode("materiallibrary", "materials"); ml.setInput(0, mrg)
    names = [n.parm("primpath").eval().split("/")[-1] for n in inp]
    ml.parm("materials").set(len(names))
    for i, nm in enumerate(names):
        mat = {"water": "water", "spray": "spray", "rocks": "rock"}[nm]
        nm_path = "/fx/" + nm
        sh = ml.createNode("mtlxstandard_surface", mat)
        for k, v in MAT_VALUES[mat].items():
            if sh.parm(k) is not None:
                sh.parm(k).set(v)
        ml.parm("matnode%d" % (i + 1)).set(mat)
        ml.parm("matpath%d" % (i + 1)).set("/materials/" + mat)
        ml.parm("assign%d" % (i + 1)).set(1)
        ml.parm("geopath%d" % (i + 1)).set("/fx/" + nm)
    ml.layoutChildren()
    cam = net.createNode("camera", "render_cam"); cam.setInput(0, ml)
    cam.parm("primpath").set("/cameras/render_cam")
    cam.parm("tx").set(0.5 * L[0]); cam.parm("ty").set(0.55 * L[1])
    cam.parm("ty").set(0.5 * L[1] + 0.25 * L[0])
    cam.parm("tz").set(0.5 * L[2] + 2.6 * max(L[0], L[1]))
    cam.parm("rx").set(-8)
    dome = net.createNode("domelight::3.0", "dome"); dome.setInput(0, cam)
    # HDRI incluido con Houdini, visible para la camara
    dome.parm("xn__inputstexturefile_control_shbh").set("set")
    dome.parm("xn__inputstexturefile_r3ah").set("$HFS/houdini/pic/hdri/HDRIHaven_kiara_5_noon_2k.rat")
    dome.parm("xn__inputskarmalightrenderlightgeo_control_y2bff").set("set")
    dome.parm("xn__inputskarmalightrenderlightgeo_xpbff").set(1)
    sun = net.createNode("distantlight::2.0", "sun"); sun.setInput(0, dome)
    sun.parm("rx").set(-50); sun.parm("ry").set(30)
    sun.parm("xn__inputsintensity_control_jeb").set("set")
    sun.parm("xn__inputsintensity_i0a").set(0.25)
    k = net.createNode("karma", "karma_render"); k.setInput(0, sun)
    k.parm("camera").set("/cameras/render_cam")
    k.parm("resolutionx").set(res[0]); k.parm("resolutiony").set(res[1])
    k.parm("samplesperpixel").set(spp)
    k.parm("engine").set("xpu")
    k.parm("picture").set("W:/Multiphase_Weta/render/%s/%s.$F4.exr" % (geo_name, geo_name))
    out = net.createNode("null", "OUT_RENDER"); out.setInput(0, k)
    out.setDisplayFlag(True)
    net.layoutChildren()
    return net

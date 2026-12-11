# Multiphase_Weta — estado del proyecto

Implementación en Python, como solver de Houdini, del paper **Wretborn, Stomakhin & Batty — "A Unified Multi-Scale Method for Simulating Two-Phase Immiscible Flows" (SIGGRAPH Asia 2026, best paper)**. Simula el agua densa y el spray disperso en un solo solver de dos fluidos.

PDF: https://cs.uwaterloo.ca/~c2batty/papers/Wretborn2026b/multiscale-flows.pdf

## Archivos
- `hip/multiphase_weta_v003.hiplc`: **escena actual**. Son las mismas seis pruebas y dos redes de render que en la v002, pero ahora corren en **GPU** por defecto y el render trae el HDRI.
- `hip/multiphase_weta_v002.hiplc`: la versión anterior, en CPU.
- `hip/multiphase_weta_v001.hiplc`: primera escena (la rotura de presa 2D de la v1). Es histórica.
- `python/mpweta/solver.py`: el solver, el mismo código para 2D y 3D (`dim`). Usa NumPy + SciPy + PyAMG y se puede probar fuera de Houdini.
- `python/mpweta/gpu_kernels.py`: kernels CUDA con CuPy. Incluye P2G con atomicAdd, G2P y un PCG fusionado (el stencil de presión en un solo kernel). Se usa cuando `device=gpu`.
- `tests/gpu_check.py` y `tests/gpu_bench.py`: comprueban que la GPU da lo mismo que la CPU y miden tiempos. Se ejecutan con `hython`, en un proceso aparte de Houdini.
- `python/mpweta/kernels.py`: P2G y G2P con Numba. Si Numba no está, el solver usa NumPy. La primera compilación tarda unos 50 s y luego queda en la caché `__pycache__`.
- `python/mpweta/hou_glue.py`: lee y escribe el estado en la geometría del Solver SOP, muestrea el SDF del obstáculo y lee el emisor.
- `python/mpweta/build.py`: crea las redes de prueba con nodos nativos.
- `pylibs/`: scipy 1.18.1, pyamg 5.4.1, numba 0.68.1, llvmlite 0.50.0, **cupy-cuda13x 14.2.0** y las librerías CUDA 13.5 de nvidia-* (cudart, nvrtc, cublas, cusparse, etc.). Se instalaron con `pip --target --no-deps` para no tocar el NumPy 2.3.2 de Houdini 22. El driver es el 621.01.

## Cómo recrear las escenas de prueba (en cualquier escena nueva)
En el Python Shell de Houdini:
```python
import sys; sys.path[:0] = ["W:/Multiphase_Weta/pylibs", "W:/Multiphase_Weta/python"]
import mpweta.build as B
B.build("MPWETA_DAM_2D", "dam2d")
B.build("MPWETA_CASCADE_2D", "cascade2d")
B.build("MPWETA_DAM_3D", "dam3d")
B.build("MPWETA_CASCADE_3D", "cascade3d")
B.build("MPWETA_WATERBOMB_2D", "waterbomb2d")
B.build("MPWETA_WATERBOMB_3D", "waterbomb3d")
B.build_render("MPWETA_WATERBOMB_3D")      # lopnet /obj/<nombre>_RENDER con Karma
```
La v002 se guardó el 2026-12-06 con todo esto. La simulación no va en el .hip, solo vive en la memoria del Solver SOP. Para guardarla en disco está `MPWETA_CACHE` (File Cache) en `cache/sim/<nombre>`.

## Red que crea build() en /obj/<nombre>
- **`MPWETA_CTRL` (null):** todos los parámetros, en las pestañas Malla, Fisica, Cierre, Solver, Splitting, Emisor/Sumidero, Fuente y Dev.
- **Fuente:**
  - En 2D es un Grid XY. En 3D es un Box seguido de Points from Volume. El espaciado es h / ppc^(1/dim).
  - Luego van `src_jitter` (Point Jitter) y `src_vol` (Attribute Create, `vol`).
  - `src_on` (Switch) permite empezar sin agua.
- **Obstáculos:** Boxes → Merge `OBSTACLES` → `obstacle_sdf` (VDB from Polygons, SDF con interior relleno, vóxel de h/2).
- **Emisor:** `EMITTER` (Grid o Box + Points from Volume) → `emitter_attrs` (Attribute Create con `vol` y `v`).
- **`MPWETA_SOLVER` (Solver SOP):** dentro, `d/s/mpweta_step` es un Python SOP con tres entradas: Prev_Frame, Input_2 (SDF) e Input_3 (emisor).
- **`MPWETA_CACHE`:** File Cache 2.0 detrás del solver. `loadfromdisk` viene apagado y deja pasar la simulación en vivo.
- **Salidas:**
  - `particles_only` (Blast de los prims) → `color_by_speed` → `OUT_PARTICLES`
  - `volumes_only` → `OUT_VOLUMES`, con los volúmenes `phi`, `alpha`, `air_speed` y `solid`.
- **Solo en 3D, preparación del render con nodos nativos:**
  - `dense_only` y `spray_only`: dos Blast por `@disp>0.5`.
  - `water_surface`: Particle Fluid Surface, en modo polígonos.
  - `spray_finer`: Attribute Adjust Float con pscale × 0.4.
  - `render_ground` (Grid) + `OBSTACLES` → `OUT_OBSTACLES`. Además están `OUT_SURFACE` y `OUT_SPRAY`.
- **`build_render()`:** crea el lopnet `/obj/<nombre>_RENDER`.
  - SOP Import con el prefijo de ruta `/fx/water`, `/fx/spray` y `/fx/rocks`.
  - Material Library con tres MtlX Standard Surface: agua (transmisión 1, IOR 1.33), spray y roca. Se comprobó con `ComputeBoundMaterial`.
  - Cámara `/cameras/render_cam`, domo, luz distante y el LOP Karma.
  - Salida en `render/<nombre>/<nombre>.$F4.exr`.

## Qué implementa (Alg. 1 del paper, en 2D y 3D)
0. **Emisor "mantener lleno":** añade partículas del patrón donde φ < `emit_phi` y fuerza su velocidad dentro de su caja. Si la caja del emisor toca una pared del dominio, esas caras de pared pasan a ser **entrada de caudal** con la velocidad del emisor. Así el emisor no aspira aire a chorro por las rendijas.
   **Sumidero `sink_xmax`:** borra el agua junto a +X y abre esa pared.
1. **Aire:** se advecta con semi-Lagrangiano RK2.
2. **Rasterizado:** B-spline cuadrática. Las partículas se reflejan en las paredes cerradas, solo para φ.
3. **Corrección de fracción:** clamp, closing morfológico de φ>φ_R (los sólidos cuentan como dentro) y una rampa seno hacia 1.
4. **Clasificación dispersa:** α = min(φ/φ_UR, 1).
5. **Cierre:** drag lineal Štrubelj–Tiselj mezclado con Stokes según α, drag cuadrático y masa virtual.
6. **Fuerzas:** gravedad en Y.
7. **Presión acoplada:** se resuelve el 2x2 por cara, lo que da un Poisson SPD, resuelto con CG + AMG e iteraciones de Picard.
   - Celdas sólidas fuera del sistema.
   - Lados abiertos (el techo, y +X si hay sumidero) con **Dirichlet hidrostático del aire**, p = ρ_a·|g|·(L_y − y), como en el paper. Con p=0 en lados verticales el aire caía libre y daba chorros de 12 m/s en la esquina.
8. **Partículas:** FLIP (ν=0.95), advección RK2, proyección fuera de los sólidos por el gradiente del SDF y splitting por volumen.

## GPU (2026-12-06)
- **Parámetros** en `MPWETA_CTRL`, pestaña Solver:
  - `device`: cpu o gpu.
  - `gpu_id`: en CUDA, el 0 es la RTX 5090 y el 1 la RTX 4070 SUPER. Ojo: nvidia-smi las numera al revés.
  - `pressure_solver`: pcg o amg.
- **Cómo funciona:**
  - Todo el solver usa `xp`, que es numpy o cupy.
  - `step()` sube el estado a la GPU, hace los substeps y lo baja al terminar. Houdini siempre ve arrays NumPy.
  - En GPU, la presión se resuelve con CG y precondicionador Jacobi, sin matriz armada. Es el mismo sistema que con AMG.
- **Equivalencia:** la GPU da los mismos resultados que la CPU (mismas iteraciones, misma Y media de las partículas) y la interpolación coincide hasta 1e-15.
- **Tiempos** (rotura de presa 3D con obstáculo, `tests/gpu_bench.py`):

  | Malla | CPU AMG | CPU PCG | GPU |
  |---|---|---|---|
  | 48x32x24, 74k partículas | 1.36 s/frame | 0.80 s/frame | 0.73 s/frame |
  | 128x80x64, 655k celdas y 1.39M partículas | — | 24.9 s/frame | **1.53 s/frame (unas 16 veces más rápida)** |

  En mallas pequeñas pesa el coste de lanzar los kernels y la ventaja es mínima. En mallas grandes la GPU gana de lejos.
- **En Houdini**, avión 3D en GPU: entre 0.5 y 1.1 s de cálculo por frame. En CPU eran 2–7 s.
- **Primera vez:** compilar los kernels de CuPy tarda unos 8 s y luego quedan en caché.

## Verificado (2026-12-06)
- **Avión 2D** (256x128, h=0.03, emisor que se mueve a 3 m/s y emite en los frames 6–34): simulado hasta el frame 60. El agua cae con la velocidad del avión, choca contra dos obstáculos, se parte en spray (cientos de splits) y sale por +X y por el techo.
- **Avión 3D** (80x40x32, h=0.06): simulado hasta el frame 60, a 2–7 s/frame y con un pico de unas 8 000 partículas.
- **Karma XPU, 960x540 y 32 spp:** frames 20, 28 y 36 en `render/MPWETA_WATERBOMB_3D/`, unos segundos por frame.
- **Bug corregido:** el estado se reiniciaba cada frame cuando h no era exacto en float32 (h=0.06). La tolerancia pasó a ser relativa (1e-6·h).
- **Mejora:** el agua que llega al techo abierto se borra (sale del dominio) en lugar de quedarse pegada.

## Verificado (2026-12-05)
- **Fuera de Houdini:**
  - Rotura de presa 2D y 3D: el volumen se conserva exacto (dV=0).
  - Cascada 2D: ninguna partícula queda dentro de los sólidos.
  - Numba y NumPy dan el mismo resultado (error < 2e-15).
- **En Houdini 22, sin errores de nodo:**

  | Caso | Malla | Frames | Coste |
  |---|---|---|---|
  | Cascada 2D | 160x120 | 48 | 0.6–2.2 s/frame; aire ≤ 8.4 m/s con agua a unos 6 m/s; remolino de aire arrastrado detrás de la lámina |
  | Rotura de presa 3D | 48x32x24, 77k partículas | 24 | 0.6–2.4 s/frame; volumen exacto |
  | Cascada 3D | 64x40x24 | 36 | 1–3.8 s/frame; unas 40k partículas en el frame 36 |

## Decisiones
- Se empezó en 2D y el 3D se hizo después con el mismo código (`dim`).
- La lógica está en el módulo Python. Fuente, obstáculos, emisor y visualización se hacen con nodos nativos.
- Los obstáculos entran como un SDF cualquiera (VDB o volumen Houdini) por la 2ª entrada del Solver SOP. Se muestrean en los centros de celda y se guardan en caché. El toggle `solid_animated` los vuelve a muestrear cada frame.
- El emisor entra como puntos con `v` y `vol` por la 3ª entrada. Debe tocar una pared para que funcione como entrada de caudal.

## Pendiente / ideas
- **Render:** el agua sale blanca porque refracta el domo blanco. Faltan un HDRI en el domo y un fondo, y quizá renderizar el spray como niebla o volumen en vez de esferas.
- **Avión:** la columna cae casi vertical porque el agua sale con la velocidad del avión y el aire la acompaña. Con una caída más alta y una malla más fina se rompería más. También se podría añadir el avión como sólido animado.
- Tensión superficial: el paper sigue a Wretborn 2025.
- Malla dispersa o adaptativa. La malla sigue siendo densa; en GPU ya llega a unas 650k celdas a 1.5 s/frame.
- **GPU:** advección del aire, morfología y `lerp` siguen siendo muchas operaciones pequeñas de CuPy. Fusionarlas en kernels propios daría más velocidad en mallas medianas. Un AMG en GPU (por ejemplo AMGX) reduciría las iteraciones de presión.
- Obstáculos animados con flujo (fluxed boundaries del paper): ahora solo hay re-muestreo.
- La corrección de fracción es una versión simplificada del §6.2.
- Fusión de partículas.
- Caso del avión que suelta agua (waterbombing).
- Render con Karma: partículas a VDB (por ejemplo Particle Fluid Surface para el agua estratificada y puntos con pscale para el spray, separados por el atributo `disp`). Renderizar solo los frames del efecto.

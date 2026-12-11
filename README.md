# mpweta — unified two-phase (water + spray) solver for Houdini

A Python implementation, running as a Houdini Solver SOP, of
**Wretborn, Stomakhin & Batty, "A Unified Multi-Scale Method for Simulating
Two-Phase Immiscible Flows" (SIGGRAPH Asia 2026)**
([paper](https://cs.uwaterloo.ca/~c2batty/papers/Wretborn2026b/multiscale-flows.pdf)).
Dense water and dispersed spray are simulated together in a single two-fluid
solver, in 2D and 3D with the same code.

This is an independent, work-in-progress implementation written for learning
and for production-style tests. It is not affiliated with the paper's authors.

## What is implemented

Following Algorithm 1 of the paper:

- Semi-Lagrangian (RK2) air advection
- Quadratic B-spline particle/grid transfers (P2G / G2P)
- Volume-fraction correction (simplified version of section 6.2)
- Dispersed-phase classification
- Closure terms: linear and quadratic drag, virtual mass
- Coupled pressure solve: per-face 2x2 system reduced to an SPD Poisson
  problem, solved with CG + AMG (CPU) or matrix-free Jacobi PCG (GPU)
- FLIP particle update, SDF collision projection, volume-based splitting
- "Keep full" emitter with inflow walls, open boundaries with hydrostatic
  Dirichlet air pressure, optional sink

## Layout

| Path | Contents |
|---|---|
| `python/mpweta/solver.py` | The solver (NumPy/SciPy/PyAMG, or CuPy); runs outside Houdini too |
| `python/mpweta/kernels.py` | Numba P2G/G2P kernels (NumPy fallback) |
| `python/mpweta/gpu_kernels.py` | CUDA kernels via CuPy: P2G with atomicAdd, G2P, fused PCG |
| `python/mpweta/hou_glue.py` | State I/O on Solver SOP geometry, obstacle SDF sampling, emitter |
| `python/mpweta/build.py` | Builds the test networks and a Karma render setup from native nodes |
| `tests/` | CPU/GPU equivalence check and benchmark (run with `hython`) |
| `docs/ESTADO.md` | Detailed project log and decisions (Spanish) |

## Usage (Houdini Python Shell)

```python
import sys; sys.path[:0] = ["<repo>/python"]
import mpweta.build as B
B.build("MPWETA_DAM_3D", "dam3d")          # also: dam2d, cascade2d, cascade3d,
                                           #       waterbomb2d, waterbomb3d
B.build_render("MPWETA_WATERBOMB_3D")      # Karma LOP network
```

Developed on Houdini 22 (Python 3.13). SciPy, PyAMG, Numba and CuPy were
installed into a separate folder with `pip --target --no-deps` so Houdini's
bundled NumPy is left untouched.

## Results so far

3D dam break with obstacle (`tests/gpu_bench.py`, RTX 5090):

| Grid | CPU AMG | CPU PCG | GPU |
|---|---|---|---|
| 48x32x24, 74k particles | 1.36 s/frame | 0.80 s/frame | 0.73 s/frame |
| 128x80x64, 1.39M particles | n/a | 24.9 s/frame | 1.53 s/frame |

GPU and CPU runs agree (same iteration counts, interpolation equal to 1e-15);
volume is conserved exactly in the dam-break tests.

## Roadmap

- Surface tension
- Sparse / adaptive grid
- Fluxed moving boundaries (currently SDF re-sampling only)
- Full fraction correction (section 6.2), particle merging
- More fused GPU kernels; GPU AMG for the pressure solve
- Automated regression tests that run without Houdini

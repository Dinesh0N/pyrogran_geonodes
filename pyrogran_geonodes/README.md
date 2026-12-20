# Smoke & Fire Voxel Solver (Blender 5.3+)

Real-time **Smoke & Fire ONLY** solver add-on for Blender 5.3+ with **zero side panels** and **zero particle/granular clutter**, engineered for smooth multi-core playback even on Intel Core i5-7200U (`AVX2 + FMA3 + OpenMP`).

## What You Get in Geometry Nodes (`Shift+A -> Simulation -> Smoke & Fire Solver`)

1. **`Smoke & Fire Solver`** (`PyroSmokeFireSolverNode`):
   - Standalone single Geometry Node styled like Blender's `XPBD Solver` (no NodeGroup selector clutter).
   - Backed by compiled C++20 AVX2+FMA+OpenMP (passive scheduling) 3-Level Geometric Multigrid Navier-Stokes + Exothermic Combustion + Fedkiw Vorticity Confinement + Clamped MacCormack advection, streamed zero-temp-file directly into Blender 5.3 OpenVDB volumes via `CubeGridTopology` + `FieldToGrid` (`Volume`, `Density Grid`, `Flame Grid`, `Temperature Grid`).
2. **`Smoke & Fire Simulation`**:
   - Clean Geometry Node Group built around `Smoke & Fire Solver`, ready to drive a mesh emitter modifier with auto-assigned `PG_Pyro_Blackbody_Mat` and optional viewport-only Domain Bounds wireframe.

## Quick Compile (Linux)

```bash
g++ -O3 -std=c++20 -march=native -mavx2 -mfma -ffast-math -fopenmp -shared -fPIC \
    cpp/smoke_fire_solver.cpp -o bin/libsmoke_fire_solver.so
```

## Verification

```bash
python3 -m unittest discover -s tests -v
```

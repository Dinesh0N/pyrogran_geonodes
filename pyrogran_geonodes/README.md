# Smoke & Fire Voxel Solver (Blender 5.3+)

Real-time **Smoke & Fire ONLY** solver add-on for Blender 5.3+ with **zero side panels** and **zero particle/granular clutter**, engineered for smooth multi-core playback even on Intel Core i5-7200U (`AVX2 + FMA3 + OpenMP`).

## What You Get in Geometry Nodes (`Shift+A -> Simulation -> Smoke & Fire Solver`)

1. **`Smoke & Fire Solver`** (`PyroSmokeFireSolverNode`):
   - Standalone completely **domain-less** Geometry Node — no domain box setup, size, offset, or wireframe required. Just set physical `Voxel Size` and play; the sparse 3D grid grows, tracks moving emitters across world space, and shrinks automatically in real time.
   - Backed by compiled C++20 AVX2+FMA+OpenMP 3-Level Geometric Multigrid Navier-Stokes + Exothermic Combustion + Fedkiw Vorticity Confinement + MacCormack/BFECC/Covector advection with zero-popping world-locked noise, streamed directly to the Vulkan/OpenGL 3D GPU raymarcher and Blender 5.3 OpenVDB volumes (`Volume`, `Density Grid`, `Flame Grid`, `Temperature Grid`, `Rest Grid`, `Sparks`).
2. **`Smoke & Fire Simulation`** & **`Smoke & Fire Modular Pipeline`**:
   - Ready-to-use Geometry Node setups combining the domain-less `Smoke & Fire Solver` with modular Houdini-style Pyro nodes and Native Blender 5.3 OpenVDB polish, sparks, ash, shockwave, and flame core FX.

## Quick Compile (Linux)

```bash
g++ -O3 -std=c++20 -march=native -mavx2 -mfma -ffast-math -fopenmp -shared -fPIC \
    cpp/smoke_fire_solver.cpp -o bin/libsmoke_fire_solver.so
```

## Verification

```bash
python3 -m unittest discover -s tests -v
```

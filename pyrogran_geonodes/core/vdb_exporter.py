"""OpenVDB (.vdb) sequence exporter (`density`, `flame`, `temperature` Kelvin, `velocity`, `divergence`, `rest`)."""

from __future__ import annotations

import math
import os
import tempfile
from typing import Tuple

import numpy as np

from . import native_solver as ns


def export_vdb_frame(
    filepath: str,
    eng: ns.VoxelSmokeFireEngine,
    dx: float,
    dom_min_world: Tuple[float, float, float],
    mask_with_density: bool = True,
    include_divergence: bool = True,
    include_rest: bool = False,
    use_display_fields: bool = True,
) -> int:
    """Export the current solver step cleanly to a standard multi-channel OpenVDB (.vdb) file."""
    import openvdb  # lazy import so module loads outside Blender/OpenVDB environments

    dx_f = float(dx)
    if not math.isfinite(dx_f) or dx_f <= 0.0:
        raise ValueError(f"Invalid voxel size dx={dx!r}")

    if use_display_fields:
        packed = eng.get_packed_dft()
        if packed.size >= eng.nx * eng.ny * eng.nz * 3:
            p4 = packed[: eng.nx * eng.ny * eng.nz * 3].reshape((eng.nx, eng.ny, eng.nz, 3))
            density = p4[..., 0]
            flame = p4[..., 1]
            temperature = p4[..., 2]
        else:
            density, flame, temperature = eng.get_arrays()
    else:
        density, flame, temperature = eng.get_arrays()

    vx, vy, vz = eng.get_velocities()
    div_arr = eng.get_divergence() if include_divergence else None
    rest_flat = eng.get_packed_rest() if include_rest else None

    bx0, by0, bz0, bx1, by1, bz1 = eng.last_bbox
    x0 = max(0, min(eng.nx, int(bx0)))
    y0 = max(0, min(eng.ny, int(by0)))
    z0 = max(0, min(eng.nz, int(bz0)))
    x1 = max(x0, min(eng.nx, int(bx1)))
    y1 = max(y0, min(eng.ny, int(by1)))
    z1 = max(z0, min(eng.nz, int(bz1)))

    grids = []
    # Align OpenVDB cell centers with solver voxel centers (i + 0.5) * dx
    origin = (
        float(dom_min_world[0] + (x0 + 0.5) * dx_f),
        float(dom_min_world[1] + (y0 + 0.5) * dx_f),
        float(dom_min_world[2] + (z0 + 0.5) * dx_f),
    )
    xf = openvdb.createLinearTransform(voxelSize=dx_f)
    xf.postTranslate(origin)

    if x1 > x0 and y1 > y0 and z1 > z0:
        d_sub = np.array(density[x0:x1, y0:y1, z0:z1], dtype=np.float32, copy=True, order="C")
        f_sub = np.array(flame[x0:x1, y0:y1, z0:z1], dtype=np.float32, copy=True, order="C")
        t_sub = np.array(temperature[x0:x1, y0:y1, z0:z1], dtype=np.float32, copy=True, order="C")
        v_sub = np.empty((x1 - x0, y1 - y0, z1 - z0, 3), dtype=np.float32, order="C")
        v_sub[..., 0] = vx[x0:x1, y0:y1, z0:z1]
        v_sub[..., 1] = vy[x0:x1, y0:y1, z0:z1]
        v_sub[..., 2] = vz[x0:x1, y0:y1, z0:z1]
        # C++ stores mg[0].rhs = -div(u); negate to export physical divergence div(u)
        div_sub = (
            np.array(div_arr[x0:x1, y0:y1, z0:z1], dtype=np.float32, copy=True, order="C")
            if div_arr is not None
            else None
        )
        if div_sub is not None:
            div_sub *= np.float32(-1.0)
        rest_sub = None
        if rest_flat is not None and rest_flat.size >= eng.nx * eng.ny * eng.nz * 3:
            r4 = rest_flat[: eng.nx * eng.ny * eng.nz * 3].reshape((eng.nx, eng.ny, eng.nz, 3))
            rest_sub = np.array(r4[x0:x1, y0:y1, z0:z1, :], dtype=np.float32, copy=True, order="C")

        if mask_with_density:
            inactive_mask = ~((d_sub > np.float32(1e-3)) | (f_sub > np.float32(1e-3)))
            d_sub[inactive_mask] = np.float32(0.0)
            f_sub[inactive_mask] = np.float32(0.0)
            t_sub[inactive_mask] = np.float32(293.15)
            v_sub[inactive_mask] = np.float32(0.0)
            if div_sub is not None:
                div_sub[inactive_mask] = np.float32(0.0)
            if rest_sub is not None:
                rest_sub[inactive_mask] = np.float32(0.0)

        for name, arr, bg_val in (
            ("density", d_sub, 0.0),
            ("flame", f_sub, 0.0),
            ("temperature", t_sub, 293.15),
        ):
            g = openvdb.FloatGrid(float(bg_val))
            g.name = name
            g.gridClass = openvdb.GridClass.FOG_VOLUME
            g.transform = xf.deepCopy()
            g.copyFromArray(arr, tolerance=1e-4)
            grids.append(g)

        if div_sub is not None:
            dg = openvdb.FloatGrid(0.0)
            dg.name = "divergence"
            dg.gridClass = openvdb.GridClass.FOG_VOLUME
            dg.transform = xf.deepCopy()
            dg.copyFromArray(div_sub, tolerance=1e-4)
            grids.append(dg)

        vg = openvdb.Vec3SGrid()
        vg.name = "velocity"
        vg.transform = xf.deepCopy()
        vg.copyFromArray(v_sub, tolerance=(1e-4, 1e-4, 1e-4))
        grids.append(vg)

        if rest_sub is not None:
            rg = openvdb.Vec3SGrid()
            rg.name = "rest"
            rg.transform = xf.deepCopy()
            rg.copyFromArray(rest_sub, tolerance=(1e-4, 1e-4, 1e-4))
            grids.append(rg)
    else:
        for name, bg_val in (("density", 0.0), ("flame", 0.0), ("temperature", 293.15)):
            g = openvdb.FloatGrid(float(bg_val))
            g.name = name
            g.gridClass = openvdb.GridClass.FOG_VOLUME
            g.transform = xf.deepCopy()
            grids.append(g)
        if include_divergence:
            dg = openvdb.FloatGrid(0.0)
            dg.name = "divergence"
            dg.gridClass = openvdb.GridClass.FOG_VOLUME
            dg.transform = xf.deepCopy()
            grids.append(dg)
        vg = openvdb.Vec3SGrid()
        vg.name = "velocity"
        vg.transform = xf.deepCopy()
        grids.append(vg)
        if include_rest:
            rg = openvdb.Vec3SGrid()
            rg.name = "rest"
            rg.transform = xf.deepCopy()
            grids.append(rg)

    abs_path = os.path.abspath(filepath)
    out_dir = os.path.dirname(abs_path)
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, suffix=".vdb.tmp")
    os.close(fd)
    try:
        openvdb.write(tmp_path, grids=grids)
        os.replace(tmp_path, abs_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return int(grids[0].activeVoxelCount())

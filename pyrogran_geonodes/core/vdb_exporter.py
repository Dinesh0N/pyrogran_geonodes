"""OpenVDB (.vdb) sequence exporter (`density`, `flame`, `temperature` Kelvin, `velocity`, `divergence`, `rest`)."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import openvdb

from . import native_solver as ns


def export_vdb_frame(
    filepath: str,
    eng: ns.VoxelSmokeFireEngine,
    dx: float,
    dom_min_world: Tuple[float, float, float],
    mask_with_density: bool = True,
    include_divergence: bool = True,
    include_rest: bool = False,
) -> int:
    """Export the current solver step cleanly to a standard multi-channel OpenVDB (.vdb) file."""
    density, flame, temperature = eng.get_arrays()
    vx, vy, vz = eng.get_velocities()
    div_arr = eng.get_divergence() if include_divergence else None
    rest_flat = eng.get_packed_rest() if include_rest else None
    x0, y0, z0, x1, y1, z1 = eng.last_bbox

    grids = []
    origin = (
        float(dom_min_world[0] + x0 * dx),
        float(dom_min_world[1] + y0 * dx),
        float(dom_min_world[2] + z0 * dx),
    )
    xf = openvdb.createLinearTransform(voxelSize=float(dx))
    xf.postTranslate(origin)

    if x1 > x0 and y1 > y0 and z1 > z0:
        d_sub = np.ascontiguousarray(density[x0:x1, y0:y1, z0:z1], dtype=np.float32)
        f_sub = np.ascontiguousarray(flame[x0:x1, y0:y1, z0:z1], dtype=np.float32)
        t_sub = np.ascontiguousarray(temperature[x0:x1, y0:y1, z0:z1], dtype=np.float32)
        v_sub = np.ascontiguousarray(
            np.stack(
                (vx[x0:x1, y0:y1, z0:z1], vy[x0:x1, y0:y1, z0:z1], vz[x0:x1, y0:y1, z0:z1]),
                axis=-1,
            ),
            dtype=np.float32,
        )
        div_sub = (
            np.ascontiguousarray(div_arr[x0:x1, y0:y1, z0:z1], dtype=np.float32)
            if div_arr is not None
            else None
        )
        rest_sub = None
        if rest_flat is not None and rest_flat.size == eng.nx * eng.ny * eng.nz * 3:
            r4 = rest_flat.reshape((eng.nx, eng.ny, eng.nz, 3))
            rest_sub = np.ascontiguousarray(r4[x0:x1, y0:y1, z0:z1, :], dtype=np.float32)

        if mask_with_density:
            active_mask = (d_sub > 1e-3) | (f_sub > 1e-3)
            d_sub = np.where(active_mask, d_sub, 0.0)
            f_sub = np.where(active_mask, f_sub, 0.0)
            t_sub = np.where(active_mask, t_sub, 293.15)
            v_sub = np.where(active_mask[..., None], v_sub, 0.0)
            if div_sub is not None:
                div_sub = np.where(active_mask, div_sub, 0.0)
            if rest_sub is not None:
                rest_sub = np.where(active_mask[..., None], rest_sub, 0.0)

        for name, arr, bg_val in (
            ("density", d_sub, 0.0),
            ("flame", f_sub, 0.0),
            ("temperature", t_sub, 293.15),
        ):
            g = openvdb.FloatGrid(float(bg_val))
            g.name = name
            g.transform = xf.deepCopy()
            g.copyFromArray(arr)
            g.prune(1e-4)
            grids.append(g)

        if div_sub is not None:
            dg = openvdb.FloatGrid(0.0)
            dg.name = "divergence"
            dg.transform = xf.deepCopy()
            dg.copyFromArray(div_sub)
            dg.prune(1e-4)
            grids.append(dg)

        vg = openvdb.Vec3SGrid()
        vg.name = "velocity"
        vg.transform = xf.deepCopy()
        vg.copyFromArray(v_sub)
        vg.prune((1e-4, 1e-4, 1e-4))
        grids.append(vg)

        if rest_sub is not None:
            rg = openvdb.Vec3SGrid()
            rg.name = "rest"
            rg.transform = xf.deepCopy()
            rg.copyFromArray(rest_sub)
            rg.prune((1e-4, 1e-4, 1e-4))
            grids.append(rg)
    else:
        for name, bg_val in (("density", 0.0), ("flame", 0.0), ("temperature", 293.15)):
            g = openvdb.FloatGrid(float(bg_val))
            g.name = name
            g.transform = xf.deepCopy()
            grids.append(g)
        if include_divergence:
            dg = openvdb.FloatGrid(0.0)
            dg.name = "divergence"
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

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    openvdb.write(filepath, grids=grids)
    return int(grids[0].activeVoxelCount())

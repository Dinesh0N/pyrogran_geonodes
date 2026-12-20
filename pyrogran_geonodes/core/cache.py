"""Zero-stall active-bbox Float16 RAM + Binary Disk cache for fluid voxels and advected particles."""

from __future__ import annotations

import hashlib
import os
import struct
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import bpy  # type: ignore[import-not-found]
except Exception:
    bpy = None  # type: ignore[assignment]
import numpy as np


_DISK_MAGIC = b"PGFC0005"
_HEADER_STRUCT = struct.Struct("<8s13i4f")


@dataclass
class CachedFrame:
    sig: Tuple[Any, ...]
    nx: int
    ny: int
    nz: int
    bbox: Tuple[int, int, int, int, int, int]
    sub_f16: np.ndarray
    part_f16: np.ndarray
    pvel_f16: np.ndarray
    ptemp_f16: np.ndarray
    dom_shift: Tuple[int, int, int] = (0, 0, 0)
    light_info: Tuple[float, float, float, float] = (0.5, 0.5, 0.25, 0.0)


class VoxelSimulationCache:
    """Bounded per-engine active-region float16 cache with optional persistent binary disk backing."""

    def __init__(self, max_frames_per_uid: int = 180) -> None:
        self.max_frames = max(24, int(max_frames_per_uid))
        self._store: Dict[str, OrderedDict[int, CachedFrame]] = {}
        self.stats: Dict[str, Dict[str, Any]] = {}

    def _bucket(self, uid: str) -> OrderedDict[int, CachedFrame]:
        b = self._store.get(uid)
        if b is None:
            b = OrderedDict()
            self._store[uid] = b
        return b

    def count(self, uid: str) -> int:
        b = self._store.get(uid)
        return len(b) if b is not None else 0

    def get_status_label(self, uid: str) -> str:
        n = self.count(uid)
        st = self.stats.get(uid)
        if not st:
            return f"RAM: {n}f" if n > 0 else "AVX2+OpenMP Live"
        mode = st.get("last", "Live")
        return f"Cache {n}f ({mode})"

    def clear(self, uid: Optional[str] = None) -> None:
        if uid is None:
            self._store.clear()
            self.stats.clear()
        else:
            self._store.pop(uid, None)
            self.stats.pop(uid, None)

    def invalidate_from(self, uid: str, start_frame: int) -> None:
        b = self._store.get(uid)
        if not b:
            return
        for f in [k for k in b.keys() if k >= start_frame]:
            del b[f]

    def _sig_hash(self, sig: Tuple[Any, ...]) -> str:
        return hashlib.blake2b(repr(sig).encode("utf-8"), digest_size=8).hexdigest()

    def _disk_path(self, uid: str, frame: int, sig: Tuple[Any, ...]) -> Optional[str]:
        bp = getattr(getattr(bpy, "data", None), "filepath", "") or ""
        if not bp:
            return None
        base_dir = os.path.splitext(bp)[0] + "_pgcache"
        h = self._sig_hash(sig)
        return os.path.join(base_dir, f"{uid}_dl_{h}_f{frame:04d}.pgc")

    def _find_entry(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        nx: int = 0,
        ny: int = 0,
        nz: int = 0,
        allow_disk: bool = False,
        match_dims: bool = False,
    ) -> Optional[Tuple[CachedFrame, str]]:
        b = self._store.get(uid)
        entry = b.get(frame) if b is not None else None
        if entry is not None:
            dims_ok = (not match_dims) or (entry.nx == nx and entry.ny == ny and entry.nz == nz)
            if entry.sig == sig and dims_ok:
                b.move_to_end(frame)
                return entry, "RAM Hit"
            self.invalidate_from(uid, frame)
            return None

        if allow_disk:
            path = self._disk_path(uid, frame, sig)
            if path and os.path.isfile(path):
                loaded = self._load_disk(path, sig, nx, ny, nz, match_dims=match_dims)
                if loaded is not None:
                    self._insert_ram(uid, frame, loaded)
                    return loaded, "Disk Hit"
        return None

    def restore(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        nx: int,
        ny: int,
        nz: int,
        out_packed_dft: np.ndarray,
        allow_disk: bool = False,
    ) -> Optional[
        Tuple[
            Tuple[int, int, int, int, int, int],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Tuple[int, int, int],
            Tuple[float, float, float, float],
        ]
    ]:
        found = self._find_entry(uid, frame, sig, nx, ny, nz, allow_disk=allow_disk, match_dims=True)
        if found is None:
            return None
        entry, hit_label = found
        self._unpack(entry, out_packed_dft)
        self.stats[uid] = {"last": hit_label}
        return (
            entry.bbox,
            np.asarray(entry.part_f16, dtype=np.float32),
            np.asarray(entry.pvel_f16, dtype=np.float32),
            np.asarray(entry.ptemp_f16, dtype=np.float32),
            entry.dom_shift,
            entry.light_info,
        )

    def restore_domainless(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        allow_disk: bool = False,
    ) -> Optional[
        Tuple[
            Tuple[int, int, int],
            Tuple[int, int, int, int, int, int],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Tuple[int, int, int],
            Tuple[float, float, float, float],
        ]
    ]:
        """Restore dynamic-grid domain-less cached frame including its per-frame (nx, ny, nz) & world origin."""
        found = self._find_entry(uid, frame, sig, allow_disk=allow_disk, match_dims=False)
        if found is None:
            return None
        entry, hit_label = found
        self.stats[uid] = {"last": hit_label}
        sub_f32 = (
            np.ascontiguousarray(entry.sub_f16, dtype=np.float32).ravel()
            if entry.sub_f16.size > 0
            else np.empty((0,), dtype=np.float32)
        )
        return (
            (int(entry.nx), int(entry.ny), int(entry.nz)),
            entry.bbox,
            sub_f32,
            np.asarray(entry.part_f16, dtype=np.float32),
            np.asarray(entry.pvel_f16, dtype=np.float32),
            np.asarray(entry.ptemp_f16, dtype=np.float32),
            entry.dom_shift,
            entry.light_info,
        )

    def restore_compact(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        nx: int = 0,
        ny: int = 0,
        nz: int = 0,
        allow_disk: bool = False,
    ) -> Optional[
        Tuple[
            Tuple[int, int, int, int, int, int],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Tuple[int, int, int],
            Tuple[float, float, float, float],
        ]
    ]:
        """Restore only active-bbox float32 DFT values without clearing/writing full-grid buffers."""
        found = self._find_entry(uid, frame, sig, nx, ny, nz, allow_disk=allow_disk, match_dims=False)
        if found is None:
            return None
        entry, hit_label = found
        self.stats[uid] = {"last": hit_label}
        sub_f32 = (
            np.ascontiguousarray(entry.sub_f16, dtype=np.float32).ravel()
            if entry.sub_f16.size > 0
            else np.empty((0,), dtype=np.float32)
        )
        return (
            entry.bbox,
            sub_f32,
            np.asarray(entry.part_f16, dtype=np.float32),
            np.asarray(entry.pvel_f16, dtype=np.float32),
            np.asarray(entry.ptemp_f16, dtype=np.float32),
            entry.dom_shift,
            entry.light_info,
        )

    def _store_entry(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        nx: int,
        ny: int,
        nz: int,
        bbox: Tuple[int, int, int, int, int, int],
        sub_f16: np.ndarray,
        particles: Optional[np.ndarray],
        particle_vels: Optional[np.ndarray],
        particle_temps: Optional[np.ndarray],
        dom_shift: Tuple[int, int, int],
        light_info: Tuple[float, float, float, float],
        write_disk: bool,
    ) -> None:
        if particles is not None and particles.size > 0:
            part_f16 = np.ascontiguousarray(particles, dtype=np.float16)
        else:
            part_f16 = np.empty((0, 3), dtype=np.float16)

        if particle_vels is not None and particle_vels.size > 0:
            pvel_f16 = np.ascontiguousarray(particle_vels, dtype=np.float16)
        else:
            pvel_f16 = np.empty((0, 3), dtype=np.float16)

        if particle_temps is not None and particle_temps.size > 0:
            ptemp_f16 = np.ascontiguousarray(particle_temps, dtype=np.float16)
        else:
            ptemp_f16 = np.empty((0,), dtype=np.float16)

        entry = CachedFrame(
            sig=sig,
            nx=nx,
            ny=ny,
            nz=nz,
            bbox=bbox,
            sub_f16=sub_f16,
            part_f16=part_f16,
            pvel_f16=pvel_f16,
            ptemp_f16=ptemp_f16,
            dom_shift=tuple(int(v) for v in dom_shift),  # type: ignore[arg-type]
            light_info=tuple(float(v) for v in light_info),  # type: ignore[arg-type]
        )
        self._insert_ram(uid, frame, entry)
        self.stats[uid] = {"last": "Sim+Disk" if write_disk else "Sim+RAM"}
        if write_disk:
            path = self._disk_path(uid, frame, sig)
            if path:
                self._save_disk(path, entry)

    def put_compact(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        nx: int,
        ny: int,
        nz: int,
        bbox: Tuple[int, int, int, int, int, int],
        sub_dft: np.ndarray,
        particles: Optional[np.ndarray] = None,
        particle_vels: Optional[np.ndarray] = None,
        particle_temps: Optional[np.ndarray] = None,
        dom_shift: Tuple[int, int, int] = (0, 0, 0),
        light_info: Tuple[float, float, float, float] = (0.5, 0.5, 0.25, 0.0),
        write_disk: bool = False,
    ) -> None:
        """Cache pre-packed compact active-bbox float32 DFT array directly as float16."""
        x0, y0, z0, x1, y1, z1 = bbox
        bx, by, bz = max(0, x1 - x0), max(0, y1 - y0), max(0, z1 - z0)
        n_vox = bx * by * bz
        if n_vox > 0 and sub_dft.size >= n_vox * 3:
            sub_f16 = np.ascontiguousarray(sub_dft[: n_vox * 3].reshape(bx, by, bz, 3), dtype=np.float16)
        else:
            sub_f16 = np.empty((0,), dtype=np.float16)
        self._store_entry(
            uid,
            frame,
            sig,
            nx,
            ny,
            nz,
            bbox,
            sub_f16,
            particles,
            particle_vels,
            particle_temps,
            dom_shift,
            light_info,
            write_disk,
        )

    def put(
        self,
        uid: str,
        frame: int,
        sig: Tuple[Any, ...],
        nx: int,
        ny: int,
        nz: int,
        bbox: Tuple[int, int, int, int, int, int],
        packed_dft: np.ndarray,
        particles: Optional[np.ndarray] = None,
        particle_vels: Optional[np.ndarray] = None,
        particle_temps: Optional[np.ndarray] = None,
        dom_shift: Tuple[int, int, int] = (0, 0, 0),
        light_info: Tuple[float, float, float, float] = (0.5, 0.5, 0.25, 0.0),
        write_disk: bool = False,
    ) -> None:
        x0, y0, z0, x1, y1, z1 = bbox
        if x1 > x0 and y1 > y0 and z1 > z0:
            view = packed_dft.reshape(nx, ny, nz, 3)
            sub_f16 = np.ascontiguousarray(view[x0:x1, y0:y1, z0:z1, :], dtype=np.float16)
        else:
            sub_f16 = np.empty((0,), dtype=np.float16)
        self._store_entry(
            uid,
            frame,
            sig,
            nx,
            ny,
            nz,
            bbox,
            sub_f16,
            particles,
            particle_vels,
            particle_temps,
            dom_shift,
            light_info,
            write_disk,
        )

    def _insert_ram(self, uid: str, frame: int, entry: CachedFrame) -> None:
        b = self._bucket(uid)
        b[frame] = entry
        b.move_to_end(frame)
        while len(b) > self.max_frames:
            b.popitem(last=False)

    def _unpack(self, entry: CachedFrame, out_packed_dft: np.ndarray) -> None:
        out_packed_dft.fill(0.0)
        x0, y0, z0, x1, y1, z1 = entry.bbox
        if x1 > x0 and y1 > y0 and z1 > z0 and entry.sub_f16.size > 0:
            view = out_packed_dft.reshape(entry.nx, entry.ny, entry.nz, 3)
            view[x0:x1, y0:y1, z0:z1, :] = entry.sub_f16

    def _save_disk(self, path: str, entry: CachedFrame) -> None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            x0, y0, z0, x1, y1, z1 = entry.bbox
            p_cnt = int(entry.part_f16.shape[0]) if entry.part_f16.ndim == 2 else 0
            hdr = _HEADER_STRUCT.pack(
                _DISK_MAGIC,
                entry.nx,
                entry.ny,
                entry.nz,
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
                p_cnt,
                entry.dom_shift[0],
                entry.dom_shift[1],
                entry.dom_shift[2],
                *entry.light_info,
            )
            tmp_path = path + ".tmp"
            with open(tmp_path, "wb") as fp:
                fp.write(hdr)
                if entry.sub_f16.size > 0:
                    fp.write(entry.sub_f16.tobytes())
                if p_cnt > 0:
                    fp.write(entry.part_f16.tobytes())
                    v_cnt = int(entry.pvel_f16.shape[0]) if entry.pvel_f16.ndim == 2 else 0
                    if v_cnt == p_cnt:
                        fp.write(entry.pvel_f16.tobytes())
                    else:
                        fp.write(np.zeros((p_cnt, 3), dtype=np.float16).tobytes())
                    if entry.ptemp_f16.size == p_cnt:
                        fp.write(entry.ptemp_f16.tobytes())
                    else:
                        fp.write(np.ones((p_cnt,), dtype=np.float16).tobytes())
            os.replace(tmp_path, path)
        except OSError:
            pass

    def _load_disk(
        self,
        path: str,
        sig: Tuple[Any, ...],
        nx: int = 0,
        ny: int = 0,
        nz: int = 0,
        match_dims: bool = False,
    ) -> Optional[CachedFrame]:
        try:
            with open(path, "rb") as fp:
                hdr_bytes = fp.read(_HEADER_STRUCT.size)
                if len(hdr_bytes) != _HEADER_STRUCT.size:
                    return None
                vals = _HEADER_STRUCT.unpack(hdr_bytes)
                magic, fnx, fny, fnz, x0, y0, z0, x1, y1, z1, p_cnt = vals[:11]
                dom_shift = (int(vals[11]), int(vals[12]), int(vals[13]))
                light_info = (float(vals[14]), float(vals[15]), float(vals[16]), float(vals[17]))
                if magic != _DISK_MAGIC:
                    return None
                if match_dims and (fnx != nx or fny != ny or fnz != nz):
                    return None
                raw = fp.read()
            vox_cnt = max(0, (x1 - x0) * (y1 - y0) * (z1 - z0) * 3)
            part_cnt = max(0, p_cnt * 3)
            vel_cnt = part_cnt
            tmp_cnt = max(0, p_cnt)
            arr = np.frombuffer(raw, dtype=np.float16)
            if arr.size != vox_cnt + part_cnt + vel_cnt + tmp_cnt:
                return None
            if vox_cnt == 0:
                sub = np.empty((0,), dtype=np.float16)
            else:
                sub = arr[:vox_cnt].reshape((x1 - x0, y1 - y0, z1 - z0, 3)).copy()
            if p_cnt == 0:
                part = np.empty((0, 3), dtype=np.float16)
                pvel = np.empty((0, 3), dtype=np.float16)
                ptemp = np.empty((0,), dtype=np.float16)
            else:
                o1 = vox_cnt + part_cnt
                o2 = o1 + vel_cnt
                part = arr[vox_cnt:o1].reshape((p_cnt, 3)).copy()
                pvel = arr[o1:o2].reshape((p_cnt, 3)).copy()
                ptemp = arr[o2:].copy()
            return CachedFrame(
                sig=sig,
                nx=int(fnx),
                ny=int(fny),
                nz=int(fnz),
                bbox=(x0, y0, z0, x1, y1, z1),
                sub_f16=sub,
                part_f16=part,
                pvel_f16=pvel,
                ptemp_f16=ptemp,
                dom_shift=dom_shift,
                light_info=light_info,
            )
        except OSError:
            return None


GLOBAL_SIM_CACHE = VoxelSimulationCache()

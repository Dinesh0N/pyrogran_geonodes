"""Zero-stall active-bbox Float16 RAM + Binary Disk cache for fluid voxels and advected particles."""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import bpy  # type: ignore[import-not-found]
except ImportError:
    bpy = None  # type: ignore[assignment]
import numpy as np


_DISK_MAGIC = b"PGFC0005"
_HEADER_STRUCT = struct.Struct("<8s13i4f")
_SAFE_UID_RE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_DISK_PAYLOAD_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_DISK_BYTES = 2 * 1024 * 1024 * 1024
_MAX_PARTICLES_HEADER = 512
_MAX_GRID_AXIS = 256


def _sanitize_uid(uid: str) -> str:
    cleaned = _SAFE_UID_RE.sub("_", str(uid or "default"))
    cleaned = cleaned.strip("_.-")[:64]
    return cleaned or "default"


def _entry_nbytes(entry: "CachedFrame") -> int:
    return (
        int(entry.sub_f16.nbytes)
        + int(entry.part_f16.nbytes)
        + int(entry.pvel_f16.nbytes)
        + int(entry.ptemp_f16.nbytes)
    )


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

    def __init__(
        self,
        max_frames_per_uid: int = 180,
        max_bytes: Optional[int] = None,
        max_disk_bytes: int = _DEFAULT_MAX_DISK_BYTES,
    ) -> None:
        self.max_frames = max(24, int(max_frames_per_uid))
        self.max_bytes = max(1, int(max_bytes)) if max_bytes is not None else None
        self.max_disk_bytes = max(1024 * 1024, int(max_disk_bytes))
        self._lock = threading.RLock()
        self._store: Dict[str, OrderedDict[int, CachedFrame]] = {}
        self._lru_order: OrderedDict[Tuple[str, int], int] = OrderedDict()
        self._bytes: int = 0
        self.stats: Dict[str, Dict[str, Any]] = {}

    def _bucket(self, uid: str) -> OrderedDict[int, CachedFrame]:
        b = self._store.get(uid)
        if b is None:
            b = OrderedDict()
            self._store[uid] = b
        return b

    def count(self, uid: str) -> int:
        with self._lock:
            b = self._store.get(uid)
            return len(b) if b is not None else 0

    def get_status_label(self, uid: str) -> str:
        with self._lock:
            n = self.count(uid)
            st = self.stats.get(uid)
            if not st:
                return f"RAM: {n}f" if n > 0 else "AVX2+OpenMP Live"
            mode = st.get("last", "Live")
            return f"Cache {n}f ({mode})"

    def clear_ram(self, uid: Optional[str] = None) -> None:
        """Clear in-memory cached entries without deleting persistent disk files."""
        with self._lock:
            if uid is None:
                self._store.clear()
                self._lru_order.clear()
                self._bytes = 0
                self.stats.clear()
            else:
                b = self._store.pop(uid, None)
                if b:
                    for f in list(b.keys()):
                        self._bytes -= self._lru_order.pop((uid, f), 0)
                    if self._bytes < 0:
                        self._bytes = 0
                self.stats.pop(uid, None)

    def _delete_disk_files(self, uid: Optional[str] = None, start_frame: Optional[int] = None) -> None:
        base_dir = self._disk_dir()
        if not base_dir or not os.path.isdir(base_dir):
            return
        real_base = os.path.realpath(base_dir)
        safe_prefix = f"{_sanitize_uid(uid)}_dl_" if uid is not None else None
        try:
            names = os.listdir(base_dir)
        except OSError:
            return
        for name in names:
            if not name.endswith(".pgc"):
                continue
            if safe_prefix is not None and not name.startswith(safe_prefix):
                continue
            if start_frame is not None:
                idx_f = name.rfind("_f")
                if idx_f < 0:
                    continue
                try:
                    frame_num = int(name[idx_f + 2 : -4])
                except ValueError:
                    continue
                if frame_num < start_frame:
                    continue
            full_path = os.path.join(base_dir, name)
            real_path = os.path.realpath(full_path)
            try:
                if os.path.commonpath([real_base, real_path]) != real_base:
                    continue
                if os.path.isfile(real_path):
                    os.unlink(real_path)
            except (OSError, ValueError):
                pass

    def clear(self, uid: Optional[str] = None, delete_disk: bool = True) -> None:
        with self._lock:
            self.clear_ram(uid)
            if delete_disk:
                self._delete_disk_files(uid=uid, start_frame=None)

    def invalidate_from(self, uid: str, start_frame: int, delete_disk: bool = True) -> None:
        with self._lock:
            b = self._store.get(uid)
            if b:
                for f in [k for k in b.keys() if k >= start_frame]:
                    del b[f]
                    self._bytes -= self._lru_order.pop((uid, f), 0)
                if self._bytes < 0:
                    self._bytes = 0
            if delete_disk:
                self._delete_disk_files(uid=uid, start_frame=int(start_frame))

    def _sig_hash(self, sig: Tuple[Any, ...]) -> str:
        return hashlib.blake2b(repr(sig).encode("utf-8"), digest_size=16).hexdigest()

    def _disk_dir(self) -> Optional[str]:
        bp = getattr(getattr(bpy, "data", None), "filepath", "") or ""
        if not bp:
            return None
        return os.path.splitext(bp)[0] + "_pgcache"

    def _disk_path(self, uid: str, frame: int, sig: Tuple[Any, ...]) -> Optional[str]:
        base_dir = self._disk_dir()
        if not base_dir:
            return None
        safe_uid = _sanitize_uid(uid)
        h = self._sig_hash(sig)
        filename = f"{safe_uid}_dl_{h}_f{int(frame):04d}.pgc"
        full_path = os.path.join(base_dir, filename)
        real_base = os.path.realpath(base_dir)
        real_path = os.path.realpath(full_path)
        try:
            if os.path.commonpath([real_base, real_path]) != real_base:
                return None
        except ValueError:
            return None
        return full_path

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
                if (uid, frame) in self._lru_order:
                    self._lru_order.move_to_end((uid, frame))
                return entry, "RAM Hit"
            # Invalidate only stale RAM entries; allow disk lookup for the new signature
            self.invalidate_from(uid, frame, delete_disk=False)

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
        with self._lock:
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
        with self._lock:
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
        with self._lock:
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
            p_arr = np.asarray(particles, dtype=np.float16)
            if p_arr.ndim == 2 and p_arr.shape[1] == 3:
                part_f16 = np.ascontiguousarray(p_arr)
            elif p_arr.ndim == 1 and p_arr.size % 3 == 0:
                part_f16 = np.ascontiguousarray(p_arr.reshape((-1, 3)))
            else:
                part_f16 = np.empty((0, 3), dtype=np.float16)
        else:
            part_f16 = np.empty((0, 3), dtype=np.float16)

        p_cnt = int(part_f16.shape[0])
        if particle_vels is not None and particle_vels.size > 0 and p_cnt > 0:
            pv_arr = np.asarray(particle_vels, dtype=np.float16)
            if pv_arr.ndim == 2 and pv_arr.shape == (p_cnt, 3):
                pvel_f16 = np.ascontiguousarray(pv_arr)
            elif pv_arr.size == p_cnt * 3:
                pvel_f16 = np.ascontiguousarray(pv_arr.reshape((p_cnt, 3)))
            else:
                pvel_f16 = np.zeros((p_cnt, 3), dtype=np.float16)
        else:
            pvel_f16 = np.empty((0, 3), dtype=np.float16)

        if particle_temps is not None and particle_temps.size == p_cnt and p_cnt > 0:
            ptemp_f16 = np.ascontiguousarray(particle_temps, dtype=np.float16).ravel()
        elif p_cnt > 0:
            ptemp_f16 = np.ones((p_cnt,), dtype=np.float16)
        else:
            ptemp_f16 = np.empty((0,), dtype=np.float16)

        if len(light_info) == 4 and all(math.isfinite(float(v)) for v in light_info):
            clean_light: Tuple[float, float, float, float] = (
                float(light_info[0]),
                float(light_info[1]),
                float(light_info[2]),
                float(light_info[3]),
            )
        else:
            clean_light = (0.5, 0.5, 0.25, 0.0)

        clean_shift: Tuple[int, int, int] = (int(dom_shift[0]), int(dom_shift[1]), int(dom_shift[2]))
        entry = CachedFrame(
            sig=sig,
            nx=int(nx),
            ny=int(ny),
            nz=int(nz),
            bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]), int(bbox[4]), int(bbox[5])),
            sub_f16=sub_f16,
            part_f16=part_f16,
            pvel_f16=pvel_f16,
            ptemp_f16=ptemp_f16,
            dom_shift=clean_shift,
            light_info=clean_light,
        )
        with self._lock:
            self._insert_ram(uid, frame, entry)
            disk_saved = False
            if write_disk:
                path = self._disk_path(uid, frame, sig)
                if path:
                    disk_saved = self._save_disk(path, entry)
            self.stats[uid] = {"last": "Sim+Disk" if disk_saved else "Sim+RAM"}

    @staticmethod
    def _clamp_bbox(
        bbox: Tuple[int, int, int, int, int, int], nx: int, ny: int, nz: int
    ) -> Tuple[int, int, int, int, int, int]:
        x0 = max(0, min(int(nx), int(bbox[0])))
        y0 = max(0, min(int(ny), int(bbox[1])))
        z0 = max(0, min(int(nz), int(bbox[2])))
        x1 = max(x0, min(int(nx), int(bbox[3])))
        y1 = max(y0, min(int(ny), int(bbox[4])))
        z1 = max(z0, min(int(nz), int(bbox[5])))
        return (x0, y0, z0, x1, y1, z1)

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
        cb = self._clamp_bbox(bbox, nx, ny, nz)
        x0, y0, z0, x1, y1, z1 = cb
        bx, by, bz = x1 - x0, y1 - y0, z1 - z0
        n_vox = bx * by * bz
        if n_vox > 0 and sub_dft is not None and sub_dft.size >= n_vox * 3:
            flat = np.asarray(sub_dft, dtype=np.float16).ravel()
            sub_f16 = np.ascontiguousarray(flat[: n_vox * 3].reshape(bx, by, bz, 3))
        else:
            cb = (0, 0, 0, 0, 0, 0)
            sub_f16 = np.empty((0,), dtype=np.float16)
        self._store_entry(
            uid,
            frame,
            sig,
            nx,
            ny,
            nz,
            cb,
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
        cb = self._clamp_bbox(bbox, nx, ny, nz)
        x0, y0, z0, x1, y1, z1 = cb
        if x1 > x0 and y1 > y0 and z1 > z0 and packed_dft.size >= int(nx) * int(ny) * int(nz) * 3:
            view = packed_dft.ravel()[: int(nx) * int(ny) * int(nz) * 3].reshape(nx, ny, nz, 3)
            sub_f16 = np.ascontiguousarray(view[x0:x1, y0:y1, z0:z1, :], dtype=np.float16)
        else:
            cb = (0, 0, 0, 0, 0, 0)
            sub_f16 = np.empty((0,), dtype=np.float16)
        self._store_entry(
            uid,
            frame,
            sig,
            nx,
            ny,
            nz,
            cb,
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
        key = (uid, frame)
        old_bytes = self._lru_order.pop(key, 0)
        self._bytes -= old_bytes
        b[frame] = entry
        b.move_to_end(frame)
        eb = _entry_nbytes(entry)
        self._lru_order[key] = eb
        self._lru_order.move_to_end(key)
        self._bytes += eb
        while len(b) > self.max_frames:
            old_f, _ = b.popitem(last=False)
            self._bytes -= self._lru_order.pop((uid, old_f), 0)
        if self.max_bytes is not None:
            while self._bytes > self.max_bytes and len(self._lru_order) > 1:
                (ev_uid, ev_f), ev_bytes = self._lru_order.popitem(last=False)
                self._bytes -= ev_bytes
                ev_b = self._store.get(ev_uid)
                if ev_b is not None:
                    ev_b.pop(ev_f, None)
                    if not ev_b:
                        del self._store[ev_uid]
        if self._bytes < 0:
            self._bytes = 0

    def _unpack(self, entry: CachedFrame, out_packed_dft: np.ndarray) -> None:
        out_packed_dft.fill(0.0)
        cb = self._clamp_bbox(entry.bbox, entry.nx, entry.ny, entry.nz)
        x0, y0, z0, x1, y1, z1 = cb
        expected = (x1 - x0) * (y1 - y0) * (z1 - z0) * 3
        if expected > 0 and entry.sub_f16.size == expected and out_packed_dft.size >= entry.nx * entry.ny * entry.nz * 3:
            view = out_packed_dft.ravel()[: entry.nx * entry.ny * entry.nz * 3].reshape(entry.nx, entry.ny, entry.nz, 3)
            view[x0:x1, y0:y1, z0:z1, :] = entry.sub_f16.reshape((x1 - x0, y1 - y0, z1 - z0, 3))

    def _prune_disk_cache(self, base_dir: str) -> None:
        try:
            entries = []
            total = 0
            for name in os.listdir(base_dir):
                if not name.endswith(".pgc"):
                    continue
                fp = os.path.join(base_dir, name)
                try:
                    st = os.stat(fp)
                except OSError:
                    continue
                total += st.st_size
                entries.append((st.st_mtime, st.st_size, fp))
            if total <= self.max_disk_bytes:
                return
            entries.sort(key=lambda item: item[0])
            for _mt, sz, fp in entries:
                if total <= self.max_disk_bytes:
                    break
                try:
                    os.unlink(fp)
                    total -= sz
                except OSError:
                    pass
        except OSError:
            pass

    def _save_disk(self, path: str, entry: CachedFrame) -> bool:
        tmp_path: Optional[str] = None
        try:
            cache_dir = os.path.dirname(path)
            os.makedirs(cache_dir, exist_ok=True)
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
            fd, tmp_path = tempfile.mkstemp(dir=cache_dir, suffix=".pgc.tmp")
            with os.fdopen(fd, "wb") as fp:
                fp.write(hdr)
                if entry.sub_f16.size > 0:
                    fp.write(memoryview(np.ascontiguousarray(entry.sub_f16)))
                if p_cnt > 0:
                    fp.write(memoryview(np.ascontiguousarray(entry.part_f16)))
                    v_cnt = int(entry.pvel_f16.shape[0]) if entry.pvel_f16.ndim == 2 else 0
                    if v_cnt == p_cnt:
                        fp.write(memoryview(np.ascontiguousarray(entry.pvel_f16)))
                    else:
                        fp.write(memoryview(np.zeros((p_cnt, 3), dtype=np.float16)))
                    if entry.ptemp_f16.size == p_cnt:
                        fp.write(memoryview(np.ascontiguousarray(entry.ptemp_f16)))
                    else:
                        fp.write(memoryview(np.ones((p_cnt,), dtype=np.float16)))
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
            self._prune_disk_cache(cache_dir)
            return True
        except OSError:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return False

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
                file_size = os.fstat(fp.fileno()).st_size
                if file_size < _HEADER_STRUCT.size:
                    return None
                hdr_bytes = fp.read(_HEADER_STRUCT.size)
                if len(hdr_bytes) != _HEADER_STRUCT.size:
                    return None
                vals = _HEADER_STRUCT.unpack(hdr_bytes)
                magic, fnx, fny, fnz, x0, y0, z0, x1, y1, z1, p_cnt = vals[:11]
                dom_shift = (int(vals[11]), int(vals[12]), int(vals[13]))
                light_info = (float(vals[14]), float(vals[15]), float(vals[16]), float(vals[17]))
                if magic != _DISK_MAGIC:
                    return None
                if not (1 <= fnx <= _MAX_GRID_AXIS and 1 <= fny <= _MAX_GRID_AXIS and 1 <= fnz <= _MAX_GRID_AXIS):
                    return None
                if match_dims and (fnx != nx or fny != ny or fnz != nz):
                    return None
                if not (0 <= x0 <= x1 <= fnx and 0 <= y0 <= y1 <= fny and 0 <= z0 <= z1 <= fnz):
                    return None
                if not (0 <= p_cnt <= _MAX_PARTICLES_HEADER):
                    return None
                if not all(math.isfinite(v) for v in light_info):
                    return None
                vox_cnt = (x1 - x0) * (y1 - y0) * (z1 - z0) * 3
                part_cnt = p_cnt * 3
                vel_cnt = part_cnt
                tmp_cnt = p_cnt
                total_elems = vox_cnt + part_cnt + vel_cnt + tmp_cnt
                expected_bytes = total_elems * 2
                if expected_bytes > _MAX_DISK_PAYLOAD_BYTES:
                    return None
                if file_size - _HEADER_STRUCT.size != expected_bytes:
                    return None
                arr = np.empty((total_elems,), dtype=np.float16)
                if expected_bytes > 0:
                    mv = memoryview(arr).cast("B")
                    n_read = fp.readinto(mv)
                    if n_read != expected_bytes:
                        return None
            if vox_cnt == 0:
                sub = np.empty((0,), dtype=np.float16)
            else:
                sub = np.ascontiguousarray(arr[:vox_cnt].reshape((x1 - x0, y1 - y0, z1 - z0, 3)))
            if p_cnt == 0:
                part = np.empty((0, 3), dtype=np.float16)
                pvel = np.empty((0, 3), dtype=np.float16)
                ptemp = np.empty((0,), dtype=np.float16)
            else:
                o1 = vox_cnt + part_cnt
                o2 = o1 + vel_cnt
                part = np.ascontiguousarray(arr[vox_cnt:o1].reshape((p_cnt, 3)))
                pvel = np.ascontiguousarray(arr[o1:o2].reshape((p_cnt, 3)))
                ptemp = np.ascontiguousarray(arr[o2:])
            return CachedFrame(
                sig=sig,
                nx=int(fnx),
                ny=int(fny),
                nz=int(fnz),
                bbox=(int(x0), int(y0), int(z0), int(x1), int(y1), int(z1)),
                sub_f16=sub,
                part_f16=part,
                pvel_f16=pvel,
                ptemp_f16=ptemp,
                dom_shift=dom_shift,
                light_info=light_info,
            )
        except (OSError, ValueError, struct.error):
            return None


GLOBAL_SIM_CACHE = VoxelSimulationCache()

"""Real-Time Modular Voxel Smoke & Fire Solver Add-on (Blender 5.3+, Node Editor Sidebar)."""

from __future__ import annotations

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]

if bpy is not None:
    from . import operators, ui
    from .core import gpu_viewport, pyro_modules, solver_node


def register() -> None:
    if bpy is None:
        raise RuntimeError("Blender 'bpy' module is required to register Smoke & Fire Solver.")
    pyro_modules.register_pyro_modules()
    solver_node.register_solver_node()
    gpu_viewport.register_gpu_viewport()
    operators.register_operators()
    ui.register_ui()


def unregister() -> None:
    if bpy is None:
        return
    ui.unregister_ui()
    operators.unregister_operators()
    gpu_viewport.unregister_gpu_viewport()
    solver_node.unregister_solver_node()
    pyro_modules.unregister_pyro_modules()


if __name__ == "__main__":
    register()

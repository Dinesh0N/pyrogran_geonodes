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
    registered = []
    steps = (
        (pyro_modules.register_pyro_modules, pyro_modules.unregister_pyro_modules),
        (solver_node.register_solver_node, solver_node.unregister_solver_node),
        (gpu_viewport.register_gpu_viewport, gpu_viewport.unregister_gpu_viewport),
        (operators.register_operators, operators.unregister_operators),
        (ui.register_ui, ui.unregister_ui),
    )
    try:
        for reg_fn, unreg_fn in steps:
            reg_fn()
            registered.append(unreg_fn)
    except Exception:
        for unreg_fn in reversed(registered):
            try:
                unreg_fn()
            except Exception:
                pass
        raise


def unregister() -> None:
    if bpy is None:
        return
    for unreg_fn in (
        ui.unregister_ui,
        operators.unregister_operators,
        solver_node.unregister_solver_node,
        gpu_viewport.unregister_gpu_viewport,
        pyro_modules.unregister_pyro_modules,
    ):
        try:
            unreg_fn()
        except Exception:
            pass


if __name__ == "__main__":
    if bpy is not None:
        register()

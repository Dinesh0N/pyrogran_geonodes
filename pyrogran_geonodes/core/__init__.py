"""Core modules for the Real-Time C++26 AVX-512/AVX2+OpenMP & GPU Compute Smoke & Fire Solver add-on."""

from importlib import import_module

__all__ = [
    "gpu_compute",
    "native_solver",
    "shader_builder",
    "sim_group",
    "solver_node",
]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

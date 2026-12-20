"""Unit and AST tests for F12/animation render persistence & Solid-mode shading gate."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from typing import Optional

ADDON_DIR = Path(__file__).resolve().parent.parent


def _load_shading_gate_from_source():
    src = (ADDON_DIR / "core" / "gpu_viewport.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="core/gpu_viewport.py")
    ns: dict[str, object] = {"Optional": Optional}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_SHADED_VIEWPORT_TYPES" for t in node.targets):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "core/gpu_viewport.py", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name == "should_draw_for_shading_type":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "core/gpu_viewport.py", "exec"), ns)
    return ns["should_draw_for_shading_type"]


class TestViewportAndRenderFixes(unittest.TestCase):
    def test_should_draw_only_for_material_and_rendered_shading(self) -> None:
        fn = _load_shading_gate_from_source()
        self.assertFalse(fn("SOLID"))
        self.assertFalse(fn("WIREFRAME"))
        self.assertFalse(fn(""))
        self.assertFalse(fn(None))
        self.assertTrue(fn("MATERIAL"))
        self.assertTrue(fn("RENDERED"))

    def test_render_handlers_are_persistent_and_cover_render_pre(self) -> None:
        src = (ADDON_DIR / "core" / "gpu_viewport.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="core/gpu_viewport.py")
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for fn_name in ("_on_render_init", "_on_render_pre", "_on_render_done"):
            self.assertIn(fn_name, funcs, f"Missing {fn_name} in gpu_viewport.py")
            decs = [ast.unparse(d) for d in funcs[fn_name].decorator_list]
            self.assertTrue(
                any(d in ("_persistent", "persistent") for d in decs),
                f"{fn_name} must be decorated with @_persistent so File->Open keeps render hooks alive",
            )
        self.assertIn("render_pre", src)
        self.assertIn("ensure_render_handlers", src)

    def test_operators_never_force_solid_viewport_shading(self) -> None:
        src = (ADDON_DIR / "operators.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="operators.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value == "SOLID":
                targets_str = " ".join(ast.unparse(t) for t in node.targets)
                self.fail(f"operators.py must not force viewport shading to SOLID ({targets_str})")

    def test_shader_and_sparks_parity_upgrades_and_eevee_save_restore(self) -> None:
        sb_src = (ADDON_DIR / "core" / "shader_builder.py").read_text(encoding="utf-8")
        self.assertIn("PG_RenderParityV4", sb_src)
        self.assertIn("_RENDER_STYLE_OVERRIDES", sb_src)
        self.assertIn("def upgrade_all_pyro_shaders_in_blend", sb_src)

        sg_src = (ADDON_DIR / "core" / "sim_group.py").read_text(encoding="utf-8")
        self.assertIn("PG_SparksParityV2", sg_src)
        self.assertIn("def upgrade_native_fx_groups_in_blend", sg_src)
        sp_start = sg_src.index("def get_or_create_native_sparks_group(")
        sp_end = sg_src.index("def upgrade_native_fx_groups_in_blend(")
        sp_body = sg_src[sp_start:sp_end]
        self.assertIn("if not has_iface:", sp_body)

        gv_src = (ADDON_DIR / "core" / "gpu_viewport.py").read_text(encoding="utf-8")
        self.assertIn("_SAVED_EEVEE_SETTINGS", gv_src)


if __name__ == "__main__":
    unittest.main()

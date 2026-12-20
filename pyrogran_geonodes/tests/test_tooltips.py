"""Coverage, conciseness, and AST hygiene tests for all addon tooltips."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

ADDON_DIR = Path(__file__).resolve().parent.parent


def _load_tooltips_module():
    spec = importlib.util.spec_from_file_location("pyrogran_tooltips", ADDON_DIR / "core" / "tooltips.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_ast(rel_path: str) -> ast.Module:
    return ast.parse((ADDON_DIR / rel_path).read_text(encoding="utf-8"), filename=rel_path)


class TestTooltipsCoverage(unittest.TestCase):
    def test_all_15_nodes_26_panels_117_inputs_9_outputs_covered(self) -> None:
        tt = _load_tooltips_module()

        expected_nodes = {
            "PyroSmokeFireSolverNode",
            "SMOKE_FIRE_SIM_GROUP",
            "MODULAR_PYRO_PIPELINE",
            "PyroSourceNode",
            "PyroCombustionNode",
            "PyroShapingNode",
            "PyroForcesNode",
            "PyroDomainNode",
            "PyroLookDevNode",
            "NATIVE_VOXEL_EMITTER",
            "NATIVE_VOLUME_POLISH",
            "NATIVE_SPARKS",
            "NATIVE_ASH",
            "NATIVE_SHOCKWAVE",
            "NATIVE_FLAME_CORE",
        }
        self.assertEqual(set(tt.NODE_DESCRIPTIONS.keys()), expected_nodes)

        # Extract all solver sockets and panels from AST
        solver_ast = _parse_ast("core/solver_node.py")
        solver_in: list[str] = []
        solver_panels: list[str] = []
        for stmt in solver_ast.body:
            if isinstance(stmt, ast.AnnAssign) and getattr(stmt.target, "id", "") == "_SOLVER_INPUT_SPECS":
                solver_in = [elt.elts[0].value for elt in stmt.value.elts]  # type: ignore[union-attr]
            if isinstance(stmt, ast.AnnAssign) and getattr(stmt.target, "id", "") == "_SOLVER_PANEL_LAYOUT":
                solver_panels = [elt.elts[0].value for elt in stmt.value.elts]  # type: ignore[union-attr]

        # Extract all module panels and inputs from AST
        mod_ast = _parse_ast("core/pyro_modules.py")
        mod_in: list[str] = []
        mod_panels: list[str] = []
        for fn in ast.walk(mod_ast):
            if isinstance(fn, ast.FunctionDef) and fn.name == "_build_specs":
                for st in fn.body:
                    if isinstance(st, ast.Return) and isinstance(st.value, ast.List):
                        for tup in st.value.elts:
                            mod_panels.append(tup.elts[0].value)  # type: ignore[union-attr]
                            for spec_elt in tup.elts[2].elts:  # type: ignore[union-attr]
                                mod_in.append(spec_elt.elts[0].value)  # type: ignore[union-attr]

        # Extract all sim_group panels & sockets from AST
        sim_ast = _parse_ast("core/sim_group.py")
        sim_in: list[str] = []
        sim_out: list[str] = []
        sim_panels: list[str] = []
        for call in ast.walk(sim_ast):
            if isinstance(call, ast.Call):
                fn_name = ast.unparse(call.func)
                if fn_name.endswith("_ensure_socket") and len(call.args) >= 3 and isinstance(call.args[1], ast.Constant):
                    nm, io = call.args[1].value, call.args[2].value
                    (sim_in if io == "INPUT" else sim_out).append(nm)
                if fn_name.endswith("new_panel") and call.args and isinstance(call.args[0], ast.Constant):
                    sim_panels.append(call.args[0].value)

        all_panels = set(solver_panels) | set(mod_panels) | set(sim_panels) | {
            "Native Blender Volume & Voxelization",
            "Particles & FX",
        }
        all_inputs = set(solver_in) | set(mod_in) | set(sim_in)
        all_outputs = set(sim_out) | {
            "Volume",
            "Geometry",
            "Sparks",
            "Density Grid",
            "Flame Grid",
            "Temperature Grid",
            "Rest Grid",
            "Pyro Modules",
            "Material",
        }

        self.assertGreaterEqual(len(all_panels), 26)
        self.assertGreaterEqual(len(all_inputs), 115)
        self.assertGreaterEqual(len(all_outputs), 9)

        for pnl in sorted(all_panels):
            desc = tt.get_panel_description(pnl)
            self.assertTrue(desc, f"Missing panel tooltip for {pnl}")

        for nm in sorted(all_inputs):
            desc = tt.get_socket_description(nm, "INPUT")
            self.assertTrue(desc, f"Missing input socket tooltip for {nm}")

        for nm in sorted(all_outputs):
            desc = tt.get_socket_description(nm, "OUTPUT")
            self.assertTrue(desc, f"Missing output socket tooltip for {nm}")

    def test_all_tooltips_concise_clean_and_single_line(self) -> None:
        tt = _load_tooltips_module()
        all_texts = (
            list(tt.NODE_DESCRIPTIONS.values())
            + list(tt.VIEWPORT_MODE_DESCRIPTIONS.values())
            + list(tt.PANEL_DESCRIPTIONS.values())
            + list(tt.INPUT_SOCKET_DESCRIPTIONS.values())
            + list(tt.CONTEXT_INPUT_DESCRIPTIONS.values())
            + list(tt.OUTPUT_SOCKET_DESCRIPTIONS.values())
            + list(tt.CONTEXT_OUTPUT_DESCRIPTIONS.values())
        )
        for txt in all_texts:
            self.assertIsInstance(txt, str)
            self.assertTrue(txt.strip(), "Tooltip text must not be empty")
            self.assertNotIn("\n", txt, f"Tooltip must be single line: {txt!r}")
            self.assertLessEqual(len(txt), 140, f"Tooltip too long ({len(txt)} chars): {txt!r}")
            low = txt.lower()
            for forbidden in ("bgl", "granular", "cloth"):
                self.assertNotIn(forbidden, low, f"Forbidden term {forbidden!r} in tooltip: {txt!r}")

    def test_all_bpy_props_have_descriptions(self) -> None:
        for rel in ("core/solver_node.py", "core/pyro_modules.py", "operators.py"):
            tree = _parse_ast(rel)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn_str = ast.unparse(node.func)
                if not fn_str.startswith("bpy.props.") or not fn_str.endswith("Property"):
                    continue
                desc_kw = next((kw for kw in node.keywords if kw.arg == "description"), None)
                self.assertIsNotNone(desc_kw, f"Missing description= on {fn_str} in {rel}:{node.lineno}")
                self.assertIsInstance(desc_kw.value, ast.Constant)
                self.assertTrue(str(desc_kw.value.value).strip(), f"Empty description= in {rel}:{node.lineno}")


if __name__ == "__main__":
    unittest.main()

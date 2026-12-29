"""Geometry Nodes Shift+A Add Menus & Blender Design System Side Panels for Pyro Smoke & Fire."""

from __future__ import annotations

from typing import Optional
import bpy

from .core import pyro_modules as pm
from .core import solver_node as sn


def _find_target_solver_for_ui(context) -> Optional[sn.PyroSmokeFireSolverNode]:
    """Locate active/selected PyroSmokeFireSolverNode, descending into active GeometryNodeGroups."""
    space = getattr(context, "space_data", None)
    if space is not None and getattr(space, "type", None) == "NODE_EDITOR":
        tree = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        active = getattr(context, "active_node", None)
        if active is not None:
            if active.bl_idname == "PyroSmokeFireSolverNode":
                return active
            if active.bl_idname == "GeometryNodeGroup" and getattr(active, "node_tree", None) is not None:
                for snode, _ in sn._iter_solver_nodes_in_tree(active.node_tree):
                    return snode
        if tree is not None:
            for node in getattr(tree, "nodes", ()):
                if not getattr(node, "select", False):
                    continue
                if node.bl_idname == "PyroSmokeFireSolverNode":
                    return node
                if node.bl_idname == "GeometryNodeGroup" and getattr(node, "node_tree", None) is not None:
                    for snode, _ in sn._iter_solver_nodes_in_tree(node.node_tree):
                        return snode
            for snode, _ in sn._iter_solver_nodes_in_tree(tree):
                return snode

    obj = getattr(context, "active_object", None) or getattr(context, "object", None)
    if obj is not None:
        mods = getattr(obj, "modifiers", ())
        act_mod = getattr(mods, "active", None)
        if act_mod is not None and act_mod.type == "NODES" and act_mod.node_group is not None:
            for snode, _ in sn._iter_solver_nodes_in_tree(act_mod.node_group):
                return snode
        for mod in mods:
            if mod.type == "NODES" and mod.node_group is not None:
                for snode, _ in sn._iter_solver_nodes_in_tree(mod.node_group):
                    return snode
    return None


class NODE_MT_pyro_modules(bpy.types.Menu):
    bl_idname = "NODE_MT_pyro_modules"
    bl_label = "Pyro Modules"
    bl_description = "Add an individual modular Pyro node (Source, Combustion, Shaping, Forces, Grid, Look-Dev)"

    def draw(self, _context):
        layout = self.layout
        items = (
            ("PyroSourceNode", "Pyro Source", "PARTICLES"),
            ("PyroCombustionNode", "Pyro Combustion", "FORCE_TURBULENCE"),
            ("PyroShapingNode", "Pyro Shaping & Algorithms", "MOD_WARP"),
            ("PyroForcesNode", "Pyro Forces & Curve", "FORCE_WIND"),
            ("PyroDomainNode", "Pyro Grid & Colliders", "GRID"),
            ("PyroLookDevNode", "Pyro Look-Dev", "MATERIAL"),
        )
        for kind, text, icon in items:
            op = layout.operator("pyrogran.add_pyro_module", text=text, icon=icon)
            op.node_kind = kind


class NODE_MT_pyro_native_fx(bpy.types.Menu):
    bl_idname = "NODE_MT_pyro_native_fx"
    bl_label = "Native Blender FX"
    bl_description = "Add native Blender 5.3 OpenVDB polish, sparks, ash, shockwave, or flame core FX groups"

    def draw(self, _context):
        layout = self.layout
        items = (
            ("NATIVE_VOXEL_EMITTER", "Native Voxel Preview", "VOLUME_DATA"),
            ("NATIVE_VOLUME_POLISH", "Native Volume Polish (GridMean + Prune)", "MOD_SMOOTH"),
            ("NATIVE_SPARKS", "Native Sparks & Embers", "LIGHT_POINT"),
            ("NATIVE_ASH", "Native Ash & Cinders", "MESH_GRID"),
            ("NATIVE_SHOCKWAVE", "Native Shockwave Ring", "MESH_TORUS"),
            ("NATIVE_FLAME_CORE", "Native Flame Core Shell", "OUTLINER_OB_VOLUME"),
        )
        for kind, text, icon in items:
            op = layout.operator("pyrogran.add_pyro_module", text=text, icon=icon)
            op.node_kind = kind


class NODE_MT_smoke_fire_solver(bpy.types.Menu):
    bl_idname = "NODE_MT_smoke_fire_solver"
    bl_label = "Smoke & Fire Solver"
    bl_description = "Add C++20 Smoke & Fire Solver, full pipeline setups, Pyro modules, and Native FX"

    def draw(self, _context):
        layout = self.layout
        layout.operator("pyrogran.add_smoke_fire_solver", text="Smoke & Fire Solver", icon="MOD_FLUIDSIM")
        layout.operator("pyrogran.add_smoke_fire_sim_group", text="Smoke & Fire Simulation", icon="NODETREE")
        layout.operator("pyrogran.add_modular_pyro_pipeline", text="Smoke & Fire Modular Pipeline", icon="NODE_COMPOSITING")
        layout.separator()
        layout.menu("NODE_MT_pyro_modules", text="Pyro Modules", icon="MODIFIER")
        layout.menu("NODE_MT_pyro_native_fx", text="Native Blender FX", icon="GEOMETRY_NODES")


class NODE_PT_pyrogran_solver(bpy.types.Panel):
    """Blender Design System sidebar panel for Pyro Presets, Bake, OpenVDB Export & Look-Dev."""

    bl_idname = "NODE_PT_pyrogran_solver"
    bl_label = "Pyro Solver"
    bl_description = "Configure presets, look-dev, RAM/disk cache, OpenVDB export, and GPU viewport engine"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pyro"

    @classmethod
    def poll(cls, context):
        space = getattr(context, "space_data", None)
        return space is not None and getattr(space, "tree_type", None) == "GeometryNodeTree"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        active_node = getattr(context, "active_node", None)
        if (
            isinstance(active_node, pm._PyroModuleBase)
            and type(active_node).draw_sidebar is not pm._PyroModuleBase.draw_sidebar
        ):
            box_m = layout.box()
            box_m.label(text=active_node.bl_label, icon=active_node.bl_icon)
            active_node.draw_sidebar(context, box_m)

        solver = _find_target_solver_for_ui(context)
        if solver is None:
            col = layout.column(align=True)
            col.label(text="No Pyro Solver in tree", icon="INFO")
            col.operator("pyrogran.add_smoke_fire_sim_group", text="Add Simulation Group", icon="NODETREE")
            col.operator("pyrogran.add_modular_pyro_pipeline", text="Add Modular Pipeline", icon="NODE_COMPOSITING")
            return

        sn.draw_solver_sidebar_ui(solver, layout)


class NODE_PT_pyrogran_modular_tools(bpy.types.Panel):
    """Collapsible sidebar sub-panel to spawn modular Pyro & Native Blender FX nodes."""

    bl_idname = "NODE_PT_pyrogran_modular_tools"
    bl_label = "Modular & Native FX"
    bl_description = "Spawn individual modular Pyro nodes and Native Blender 5.3 FX sub-groups"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pyro"
    bl_parent_id = "NODE_PT_pyrogran_solver"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = False

        col_s = layout.column(align=True)
        col_s.operator("pyrogran.add_smoke_fire_sim_group", text="Unified Simulation Group", icon="NODETREE")
        col_s.operator("pyrogran.add_modular_pyro_pipeline", text="Modular Pipeline Setup", icon="NODE_COMPOSITING")
        col_s.operator("pyrogran.add_smoke_fire_solver", text="Core Solver Only", icon="MOD_FLUIDSIM")

        box_p = layout.box()
        box_p.label(text="Pyro Modules", icon="MODIFIER")
        col_p = box_p.column(align=True)
        for kind, text, icon in (
            ("PyroSourceNode", "Source", "PARTICLES"),
            ("PyroCombustionNode", "Combustion", "FORCE_TURBULENCE"),
            ("PyroShapingNode", "Shaping & Algorithms", "MOD_WARP"),
            ("PyroForcesNode", "Forces & Curve", "FORCE_WIND"),
            ("PyroDomainNode", "Grid & Colliders", "GRID"),
            ("PyroLookDevNode", "Look-Dev", "MATERIAL"),
        ):
            op = col_p.operator("pyrogran.add_pyro_module", text=text, icon=icon)
            op.node_kind = kind

        box_n = layout.box()
        box_n.label(text="Native Blender 5.3 FX", icon="GEOMETRY_NODES")
        col_n = box_n.column(align=True)
        for kind, text, icon in (
            ("NATIVE_VOXEL_EMITTER", "Voxel Emitter Preview", "VOLUME_DATA"),
            ("NATIVE_VOLUME_POLISH", "Volume Polish (GridMean+Prune)", "MOD_SMOOTH"),
            ("NATIVE_SPARKS", "Sparks & Embers", "LIGHT_POINT"),
            ("NATIVE_ASH", "Ash & Cinders", "MESH_GRID"),
            ("NATIVE_SHOCKWAVE", "Shockwave Ring", "MESH_TORUS"),
            ("NATIVE_FLAME_CORE", "Flame Core Shell", "OUTLINER_OB_VOLUME"),
        ):
            op = col_n.operator("pyrogran.add_pyro_module", text=text, icon=icon)
            op.node_kind = kind


def _draw_smoke_fire_add_menu(self, context) -> None:
    space = getattr(context, "space_data", None)
    if getattr(space, "tree_type", None) == "GeometryNodeTree":
        self.layout.separator()
        self.layout.menu("NODE_MT_smoke_fire_solver", text="Smoke & Fire Solver", icon="MOD_FLUIDSIM")


CLASSES = (
    NODE_MT_pyro_modules,
    NODE_MT_pyro_native_fx,
    NODE_MT_smoke_fire_solver,
    NODE_PT_pyrogran_solver,
    NODE_PT_pyrogran_modular_tools,
)


def register_ui() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    for menu_name in ("NODE_MT_gn_simulation_base", "NODE_MT_gn_all_base"):
        menu_cls = getattr(bpy.types, menu_name, None)
        if menu_cls is not None and hasattr(menu_cls, "append"):
            try:
                while _draw_smoke_fire_add_menu in getattr(menu_cls, "_dyn_ui_initialize", lambda: ())():
                    menu_cls.remove(_draw_smoke_fire_add_menu)
            except Exception:
                pass
            try:
                menu_cls.remove(_draw_smoke_fire_add_menu)
            except Exception:
                pass
            menu_cls.append(_draw_smoke_fire_add_menu)


def unregister_ui() -> None:
    for menu_name in ("NODE_MT_gn_simulation_base", "NODE_MT_gn_all_base"):
        menu_cls = getattr(bpy.types, menu_name, None)
        if menu_cls is not None and hasattr(menu_cls, "remove"):
            for _ in range(16):
                try:
                    menu_cls.remove(_draw_smoke_fire_add_menu)
                except ValueError:
                    break
                except Exception:
                    break
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass

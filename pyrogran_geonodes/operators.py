"""Operators to add standalone Solver, Simulation Group, Modular Pipeline, & individual Pyro/Native FX nodes."""

from __future__ import annotations

from typing import Optional, Tuple
import bpy

from .core import shader_builder as sb
from .core import sim_group as sg
from .core import solver_node as sn
from .core import tooltips as tt


_ALLOWED_MODULE_KINDS = {
    "PyroSourceNode",
    "PyroCombustionNode",
    "PyroShapingNode",
    "PyroForcesNode",
    "PyroDomainNode",
    "PyroLookDevNode",
}

_SAVED_SHADOW_FLAGS: dict[str, bool] = {}


def _find_active_tree_and_modifier(
    context, default_tree_name: str
) -> Tuple[bpy.types.NodeTree, Optional[bpy.types.Modifier], Optional[bpy.types.Object], Tuple[float, float], bool]:
    space = getattr(context, "space_data", None)
    obj = getattr(context, "active_object", None) or getattr(context, "object", None)
    nt = None
    mod = None
    base_xy = (0.0, 0.0)
    created_new = False

    if space is not None and getattr(space, "type", None) == "NODE_EDITOR":
        cand = getattr(space, "edit_tree", None) or getattr(space, "node_tree", None)
        if (
            cand is not None
            and getattr(cand, "bl_idname", "") == "GeometryNodeTree"
            and getattr(cand, "library", None) is None
        ):
            nt = cand
        if hasattr(space, "cursor_location"):
            base_xy = (float(space.cursor_location[0]), float(space.cursor_location[1]))

    if nt is None:
        if obj is not None:
            mods = getattr(obj, "modifiers", ())
            act_mod = getattr(mods, "active", None)
            if (
                act_mod is not None
                and act_mod.type == "NODES"
                and act_mod.node_group is not None
                and getattr(act_mod.node_group, "library", None) is None
            ):
                mod = act_mod
                nt = act_mod.node_group
            else:
                for m in mods:
                    if m.type == "NODES" and m.node_group is not None and getattr(m.node_group, "library", None) is None:
                        mod = m
                        nt = m.node_group
                        break
        if nt is None:
            nt = bpy.data.node_groups.new(default_tree_name, "GeometryNodeTree")
            created_new = True
            if obj is not None:
                mod = obj.modifiers.new("SmokeFire_Solver", "NODES")
                mod.node_group = nt
    elif obj is not None:
        mods = getattr(obj, "modifiers", ())
        act_mod = getattr(mods, "active", None)
        if act_mod is not None and act_mod.type == "NODES" and act_mod.node_group == nt:
            mod = act_mod
        else:
            for m in mods:
                if m.type == "NODES" and m.node_group == nt:
                    mod = m
                    break

    return nt, mod, obj, base_xy, created_new


def _find_selected_curve(context, active_obj: Optional[bpy.types.Object]) -> Optional[bpy.types.Object]:
    for sel in getattr(context, "selected_objects", ()):
        if getattr(sel, "type", "") == "CURVE":
            return sel
    if active_obj is not None and getattr(active_obj, "type", "") == "CURVE":
        return active_obj
    return None


def _bind_selected_curve_on_add(
    context,
    host_obj: Optional[bpy.types.Object],
    target_tree: Optional[bpy.types.NodeTree],
    specific_solver=None,
) -> Optional[bpy.types.Object]:
    curve_obj = _find_selected_curve(context, host_obj)
    if curve_obj is None or host_obj is None or curve_obj == host_obj:
        return None
    if specific_solver is not None:
        sn.bind_curve_to_solver(specific_solver, host_obj, curve_obj, set_preset=True)
        return curve_obj
    if target_tree is not None:
        for node, _wstack in sn._iter_solver_nodes_in_tree(target_tree):
            sn.bind_curve_to_solver(node, host_obj, curve_obj, set_preset=True)
            return curve_obj
    return None


def _set_obj_shadow_override(obj: bpy.types.Object, enabled: bool) -> None:
    if not hasattr(obj, "visible_shadow"):
        return
    key = getattr(obj, "name_full", obj.name)
    if not enabled:
        if key not in _SAVED_SHADOW_FLAGS:
            _SAVED_SHADOW_FLAGS[key] = bool(obj.visible_shadow)
        obj.visible_shadow = False
    elif key in _SAVED_SHADOW_FLAGS:
        obj.visible_shadow = _SAVED_SHADOW_FLAGS.pop(key)


def apply_realtime_viewport_mode(
    scene: Optional[bpy.types.Scene],
    mode: str = "GPU_QUALITY",
    host_obj: Optional[bpy.types.Object] = None,
) -> None:
    """Configure EEVEE Next Vulkan/OpenGL volume & shadow settings and GPU Direct viewport mode."""
    from .core import gpu_viewport as gv

    norm_mode = gv.set_viewport_mode(mode)
    if scene is None:
        return
    disable_shadow = norm_mode != "CINEMA"
    if host_obj is not None:
        _set_obj_shadow_override(host_obj, enabled=not disable_shadow)
    for obj in scene.objects:
        for md in obj.modifiers:
            if md.type == "NODES" and md.node_group is not None:
                if any(True for _ in sn._iter_solver_nodes_in_tree(md.node_group)):
                    _set_obj_shadow_override(obj, enabled=not disable_shadow)
                    break

    rim = bpy.data.objects.get("PG_RimLight")
    if rim is not None and rim.type == "LIGHT" and getattr(rim, "data", None) is not None:
        rim.data.use_shadow = norm_mode == "CINEMA"

    ee = getattr(scene, "eevee", None)
    if ee is None:
        return

    if norm_mode == "CINEMA":
        gv.restore_user_eevee_settings(scene)
        return

    gv.save_user_eevee_settings_once(scene)
    if hasattr(ee, "volumetric_tile_size"):
        ee.volumetric_tile_size = "8"
    if hasattr(ee, "volumetric_samples"):
        ee.volumetric_samples = 16
    if hasattr(ee, "use_volumetric_shadows"):
        ee.use_volumetric_shadows = False
    if hasattr(ee, "taa_samples"):
        ee.taa_samples = 1
    if hasattr(ee, "use_taa_reprojection"):
        ee.use_taa_reprojection = False
    if hasattr(ee, "use_shadows"):
        ee.use_shadows = False
    if hasattr(ee, "shadow_resolution_scale"):
        ee.shadow_resolution_scale = 0.25


def _init_solver_frame(
    obj: Optional[bpy.types.Object],
    context,
    mod: Optional[bpy.types.Modifier],
    top_tree: Optional[bpy.types.NodeTree],
) -> None:
    from .core import gpu_viewport as gv

    scene = getattr(context, "scene", None)
    apply_realtime_viewport_mode(scene, gv.get_viewport_mode(), host_obj=obj)
    if obj is None or scene is None or top_tree is None:
        return
    for node, wstack in sn._iter_solver_nodes_in_tree(top_tree):
        sn.step_solver_node(node, obj, scene, mod=mod, top_tree=top_tree, wrapper_stack=wstack)


class PYROGRAN_OT_add_smoke_fire_solver(bpy.types.Operator):
    bl_idname = "pyrogran.add_smoke_fire_solver"
    bl_label = "Smoke & Fire Solver"
    bl_description = tt.NODE_DESCRIPTIONS["PyroSmokeFireSolverNode"]
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return context is not None and getattr(context, "scene", None) is not None

    def execute(self, context):
        nt, mod, obj, base_xy, created_new = _find_active_tree_and_modifier(context, "PG_SmokeFire_Tree")
        solver = None
        out_n = None
        created_out = False
        try:
            for n in nt.nodes:
                n.select = False

            only_default_io = len(nt.nodes) == 0 or all(
                n.bl_idname in ("NodeGroupInput", "NodeGroupOutput") for n in nt.nodes
            )

            solver = nt.nodes.new("PyroSmokeFireSolverNode")
            solver.location = base_xy
            solver.select = True
            nt.nodes.active = solver

            default_mat = sb.get_or_create_pyro_material()
            if "Material" in solver.inputs and solver.inputs["Material"].default_value is None:
                solver.inputs["Material"].default_value = default_mat

            if only_default_io:
                sn._ensure_socket(nt, "Geometry", "INPUT", "NodeSocketGeometry")
                sn._ensure_socket(nt, "Geometry", "OUTPUT", "NodeSocketGeometry")
                out_n = next((n for n in nt.nodes if n.bl_idname == "NodeGroupOutput"), None)
                if out_n is None:
                    out_n = nt.nodes.new("NodeGroupOutput")
                    created_out = True
                out_n.location = (base_xy[0] + 340.0, base_xy[1])
                nt.links.new(solver.outputs["Volume"], out_n.inputs["Geometry"])

            bound_curve = _bind_selected_curve_on_add(context, obj, nt, specific_solver=solver)
            _init_solver_frame(obj, context, mod, nt)
        except Exception as exc:
            if solver is not None:
                try:
                    nt.nodes.remove(solver)
                except Exception:
                    pass
            if created_out and out_n is not None:
                try:
                    nt.nodes.remove(out_n)
                except Exception:
                    pass
            if created_new:
                if mod is not None and obj is not None:
                    try:
                        obj.modifiers.remove(mod)
                    except Exception:
                        pass
                try:
                    if nt.users == 0:
                        bpy.data.node_groups.remove(nt)
                except Exception:
                    pass
            self.report({"ERROR"}, f"Failed to add Smoke & Fire Solver: {exc}")
            return {"CANCELLED"}
        if bound_curve is not None:
            self.report({"INFO"}, f"Added Smoke & Fire Solver following curve '{bound_curve.name}'")
        else:
            self.report({"INFO"}, "Added standalone Smoke & Fire Solver node")
        return {"FINISHED"}


def _install_top_group(op: bpy.types.Operator, context, sim_nt: bpy.types.NodeTree, label: str):
    nt, mod, obj, base_xy, created_new = _find_active_tree_and_modifier(context, label)
    old_tree = mod.node_group if mod is not None else None
    grp = None
    installed_mod = False
    try:
        only_default_io = len(nt.nodes) == 0 or all(
            n.bl_idname in ("NodeGroupInput", "NodeGroupOutput") for n in nt.nodes
        )

        if (created_new or only_default_io) and mod is not None:
            mod.node_group = sim_nt
            installed_mod = True
            if old_tree is not None and old_tree != sim_nt and old_tree.users == 0:
                bpy.data.node_groups.remove(old_tree)
                old_tree = None
            sg.sync_gn_modifier_defaults(mod, obj)
            default_mat = sb.get_or_create_pyro_material()
            item = sn._find_interface_socket(sim_nt, "Material", "INPUT")
            if item is not None:
                sg.set_gn_modifier_input(mod, item.identifier, default_mat, obj)
            active_tree = sim_nt
        else:
            for n in nt.nodes:
                n.select = False
            grp = nt.nodes.new("GeometryNodeGroup")
            grp.node_tree = sim_nt
            tt.sync_node_instance_socket_tooltips(grp)
            grp.label = label
            grp.location = base_xy
            grp.select = True
            nt.nodes.active = grp
            active_tree = nt

        bound_curve = _bind_selected_curve_on_add(context, obj, active_tree)
        _init_solver_frame(obj, context, mod, active_tree)
    except Exception as exc:
        if grp is not None:
            try:
                nt.nodes.remove(grp)
            except Exception:
                pass
        if installed_mod and mod is not None:
            if created_new and obj is not None:
                try:
                    obj.modifiers.remove(mod)
                except Exception:
                    pass
            elif old_tree is not None:
                try:
                    mod.node_group = old_tree
                except Exception:
                    pass
        if created_new and nt != sim_nt:
            try:
                if nt.users == 0:
                    bpy.data.node_groups.remove(nt)
            except Exception:
                pass
        op.report({"ERROR"}, f"Failed to add {label}: {exc}")
        return {"CANCELLED"}
    if bound_curve is not None:
        op.report({"INFO"}, f"Added {label} following curve '{bound_curve.name}'")
    else:
        op.report({"INFO"}, f"Added {label}")
    return {"FINISHED"}


class PYROGRAN_OT_add_smoke_fire_sim_group(bpy.types.Operator):
    bl_idname = "pyrogran.add_smoke_fire_sim_group"
    bl_label = "Smoke & Fire Simulation"
    bl_description = tt.NODE_DESCRIPTIONS["SMOKE_FIRE_SIM_GROUP"]
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return context is not None and getattr(context, "scene", None) is not None

    def execute(self, context):
        sim_nt = sg.get_or_create_smoke_fire_sim_group("Smoke & Fire Simulation")
        return _install_top_group(self, context, sim_nt, "Smoke & Fire Simulation")


class PYROGRAN_OT_add_modular_pyro_pipeline(bpy.types.Operator):
    bl_idname = "pyrogran.add_modular_pyro_pipeline"
    bl_label = "Smoke & Fire Modular Pipeline"
    bl_description = tt.NODE_DESCRIPTIONS["MODULAR_PYRO_PIPELINE"]
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return context is not None and getattr(context, "scene", None) is not None

    def execute(self, context):
        mod_nt = sg.get_or_create_modular_pyro_group("Smoke & Fire Modular Pipeline")
        return _install_top_group(self, context, mod_nt, "Smoke & Fire Modular Pipeline")


class PYROGRAN_OT_add_pyro_module(bpy.types.Operator):
    bl_idname = "pyrogran.add_pyro_module"
    bl_label = "Add Pyro Module / Native FX Node"
    bl_description = "Add an individual modular Pyro node or Native Blender FX sub-group"
    bl_options = {"REGISTER", "UNDO"}

    node_kind: bpy.props.StringProperty(
        description="Pyro module or Native FX node type to add",
        default="PyroSourceNode",
    )

    @classmethod
    def poll(cls, context) -> bool:
        return context is not None and getattr(context, "scene", None) is not None

    @classmethod
    def description(cls, _context, properties) -> str:
        kind = getattr(properties, "node_kind", "") if properties is not None else ""
        return tt.get_node_description(kind) or cls.bl_description

    def execute(self, context):
        native_builders = {
            "NATIVE_VOXEL_EMITTER": ("Native Voxel Preview", sg.get_or_create_native_voxel_emitter_group),
            "NATIVE_VOLUME_POLISH": ("Native Volume Polish", sg.get_or_create_native_volume_polish_group),
            "NATIVE_SPARKS": ("Native Sparks & Embers", sg.get_or_create_native_sparks_group),
            "NATIVE_ASH": ("Native Ash & Cinders", sg.get_or_create_native_ash_group),
            "NATIVE_SHOCKWAVE": ("Native Shockwave Ring", sg.get_or_create_native_shockwave_group),
            "NATIVE_FLAME_CORE": ("Native Flame Core Shell", sg.get_or_create_native_flame_core_group),
        }
        if self.node_kind not in native_builders and self.node_kind not in _ALLOWED_MODULE_KINDS:
            self.report({"WARNING"}, f"Unsupported Pyro module type: {self.node_kind}")
            return {"CANCELLED"}

        nt, mod, obj, base_xy, created_new = _find_active_tree_and_modifier(context, "PG_SmokeFire_Tree")
        node = None
        try:
            for n in nt.nodes:
                n.select = False

            if self.node_kind in native_builders:
                label, builder = native_builders[self.node_kind]
                sub_nt = builder()
                node = nt.nodes.new("GeometryNodeGroup")
                node.node_tree = sub_nt
                tt.sync_node_instance_socket_tooltips(node, node_kind=self.node_kind)
                node.label = label
            else:
                node = nt.nodes.new(self.node_kind)
                if self.node_kind == "PyroLookDevNode" and "Material" in node.inputs:
                    node.inputs["Material"].default_value = sb.get_or_create_pyro_material()

            node.location = base_xy
            node.select = True
            nt.nodes.active = node
        except Exception as exc:
            if node is not None:
                try:
                    nt.nodes.remove(node)
                except Exception:
                    pass
            if created_new:
                if mod is not None and obj is not None:
                    try:
                        obj.modifiers.remove(mod)
                    except Exception:
                        pass
                try:
                    if nt.users == 0:
                        bpy.data.node_groups.remove(nt)
                except Exception:
                    pass
            self.report({"ERROR"}, f"Failed to add module '{self.node_kind}': {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added {node.label or node.name}")
        return {"FINISHED"}


class PYROGRAN_OT_set_viewport_perf_mode(bpy.types.Operator):
    bl_idname = "pyrogran.set_viewport_perf_mode"
    bl_label = "Set Viewport Engine Mode"
    bl_description = "Switch real-time Vulkan/OpenGL 3D GPU Raymarcher (GPU HQ / GPU 60FPS) or full EEVEE OpenVDB Volume"
    bl_options = {"REGISTER"}

    mode: bpy.props.EnumProperty(
        name="Mode",
        description="Viewport rendering engine (GPU HQ, GPU 60FPS, or EEVEE OpenVDB)",
        items=[
            ("GPU_QUALITY", "GPU HQ", "Full-res depth-tested native Vulkan/OpenGL 3D GPU raymarcher"),
            ("GPU_60FPS", "GPU 60FPS", "0.6x offscreen GPU raymarcher for maximum real-time FPS"),
            ("CINEMA", "EEVEE Vol", "Full Blender Geometry Nodes OpenVDB Volume in viewport"),
            ("BALANCED", "GPU HQ (Legacy)", "Alias for GPU HQ mode"),
            ("ULTRA_60FPS", "GPU 60FPS (Legacy)", "Alias for GPU 60FPS mode"),
        ],
        default="GPU_QUALITY",
    )

    @classmethod
    def poll(cls, context) -> bool:
        from .core import gpu_viewport as gv

        return context is not None and not gv.is_rendering()

    @classmethod
    def description(cls, _context, properties) -> str:
        mode = getattr(properties, "mode", "") if properties is not None else ""
        return tt.VIEWPORT_MODE_DESCRIPTIONS.get(mode, cls.bl_description)

    def execute(self, context):
        from .core import gpu_viewport as gv

        scene = getattr(context, "scene", None)
        norm_mode = gv.normalize_viewport_mode(self.mode)
        apply_realtime_viewport_mode(scene, norm_mode)
        if scene is not None:
            sn._on_frame_change_post(scene)
        sn._tag_all_viewports_redraw()
        label_map = {"GPU_QUALITY": "GPU HQ", "GPU_60FPS": "GPU 60FPS", "CINEMA": "EEVEE Vol"}
        self.report({"INFO"}, f"Pyro Viewport Engine: {label_map.get(norm_mode, norm_mode)}")
        return {"FINISHED"}


CLASSES = (
    PYROGRAN_OT_add_smoke_fire_solver,
    PYROGRAN_OT_add_smoke_fire_sim_group,
    PYROGRAN_OT_add_modular_pyro_pipeline,
    PYROGRAN_OT_add_pyro_module,
    PYROGRAN_OT_set_viewport_perf_mode,
)


def register_operators() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister_operators() -> None:
    _SAVED_SHADOW_FLAGS.clear()
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass

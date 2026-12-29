"""Modular Blender 5.3 Native Geometry Node Groups & Master Pyro Pipelines."""

from __future__ import annotations

from typing import Any, Optional, Tuple
import bpy

from . import shader_builder as sb
from . import solver_node as sn
from . import tooltips as tt


def set_gn_modifier_input(
    modifier: bpy.types.Modifier,
    identifier: str,
    value: Any,
    obj: bpy.types.Object | None = None,
    update_obj: bool = True,
) -> bool:
    """Set a Geometry Nodes modifier input using Blender 5.3 RNA properties API."""
    props = getattr(modifier, "properties", None)
    inputs = getattr(props, "inputs", None) if props is not None else None
    if inputs is not None:
        sock = getattr(inputs, identifier, None)
        if sock is not None and hasattr(sock, "value"):
            try:
                sock.value = value
                if update_obj and obj is not None:
                    obj.update_tag()
                return True
            except (TypeError, ValueError):
                pass
    try:
        modifier[identifier] = value
        if update_obj and obj is not None:
            obj.update_tag()
        return True
    except (TypeError, ValueError, KeyError):
        return False


def sync_gn_modifier_defaults(modifier: bpy.types.Modifier, obj: bpy.types.Object | None = None) -> None:
    """Propagate NodeTree interface defaults into Blender 5.3 modifier runtime inputs."""
    nt = getattr(modifier, "node_group", None)
    if nt is None:
        return
    changed = False
    for item in nt.interface.items_tree:
        if getattr(item, "item_type", "SOCKET") != "SOCKET" or getattr(item, "in_out", None) != "INPUT":
            continue
        if not hasattr(item, "default_value"):
            continue
        stype = getattr(item, "socket_type", "")
        val = item.default_value
        if val is None and stype not in ("NodeSocketMaterial", "NodeSocketObject", "NodeSocketCollection"):
            continue
        if hasattr(val, "__len__") and not isinstance(val, (str, bytes)):
            if "Int" in stype:
                val = tuple(int(v) for v in val)
            elif "Bool" in stype:
                val = tuple(bool(v) for v in val)
            else:
                val = tuple(float(v) for v in val)
        if set_gn_modifier_input(modifier, item.identifier, val, obj=None, update_obj=False):
            changed = True
    if changed and obj is not None:
        obj.update_tag()


def _new_math(nt: bpy.types.NodeTree, op: str, loc: Tuple[float, float]) -> bpy.types.Node:
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = loc
    return n


def _new_vec_math(nt: bpy.types.NodeTree, op: str, loc: Tuple[float, float]) -> bpy.types.Node:
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = loc
    return n


def _new_frame(nt: bpy.types.NodeTree, label: str, color: Tuple[float, float, float]) -> bpy.types.Node:
    frm = nt.nodes.new("NodeFrame")
    frm.label = label
    frm.use_custom_color = True
    frm.color = color
    frm.label_size = 16
    return frm


def _tree_has_sockets(
    nt: Optional[bpy.types.NodeTree],
    req_inputs: Tuple[Any, ...],
    req_outputs: Tuple[Any, ...],
) -> bool:
    """Return True if an existing NodeTree already has nodes and all expected interface sockets."""
    if nt is None or len(nt.nodes) == 0:
        return False

    def _matches(spec: Any, in_out: str) -> bool:
        if isinstance(spec, tuple):
            nm, stype = spec
            sock = sn._find_interface_socket(nt, nm, in_out)
            return sock is not None and getattr(sock, "socket_type", stype) == stype
        return sn._find_interface_socket(nt, spec, in_out) is not None

    return all(_matches(sp, "INPUT") for sp in req_inputs) and all(
        _matches(sp, "OUTPUT") for sp in req_outputs
    )


def get_or_create_native_voxel_emitter_group(
    name: str = "PG Native Voxel Emitter",
) -> bpy.types.NodeTree:
    """Native Blender 5.3 Mesh-to-Density & SDF Grid voxelization preview sub-group."""
    node_kind = "NATIVE_VOXEL_EMITTER"
    nt = bpy.data.node_groups.get(name)
    if _tree_has_sockets(
        nt,
        ("Mesh", "Enable Preview", "Voxel Size", "Density", "Material"),
        ("Volume",),
    ):
        if nt is not None and not getattr(nt, "description", ""):
            tt.apply_tree_tooltips(nt, node_kind)
        return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    nt.nodes.clear()
    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]

    sn._ensure_socket(nt, "Mesh", "INPUT", "NodeSocketGeometry", node_kind=node_kind)
    sn._ensure_socket(nt, "Enable Preview", "INPUT", "NodeSocketBool", False, node_kind=node_kind)
    sn._ensure_socket(nt, "Voxel Size", "INPUT", "NodeSocketFloat", 0.08, 0.01, 1.0, node_kind=node_kind)
    sn._ensure_socket(nt, "Density", "INPUT", "NodeSocketFloat", 1.5, 0.0, 20.0, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Material", "INPUT", "NodeSocketMaterial", sb.get_or_create_pyro_material(), node_kind=node_kind
    )
    sn._ensure_socket(nt, "Volume", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-420, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (560, 0)

    m2d = nt.nodes.new("GeometryNodeMeshToDensityGrid")
    m2d.location = (-160, 60)
    m2d.inputs["Gradient Width"].default_value = 0.18
    nt.links.new(in_n.outputs["Mesh"], m2d.inputs["Mesh"])
    nt.links.new(in_n.outputs["Density"], m2d.inputs["Density"])
    nt.links.new(in_n.outputs["Voxel Size"], m2d.inputs["Voxel Size"])

    sng = nt.nodes.new("GeometryNodeStoreNamedGrid")
    sng.data_type = "FLOAT"
    sng.location = (60, 60)
    sng.inputs["Name"].default_value = "density"
    nt.links.new(m2d.outputs["Density Grid"], sng.inputs["Grid"])

    mat_n = nt.nodes.new("GeometryNodeSetMaterial")
    mat_n.location = (240, 60)
    nt.links.new(sng.outputs["Volume"], mat_n.inputs["Geometry"])
    nt.links.new(in_n.outputs["Material"], mat_n.inputs["Material"])

    sw = nt.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    sw.location = (400, 0)
    nt.links.new(in_n.outputs["Enable Preview"], sw.inputs["Switch"])
    nt.links.new(mat_n.outputs["Geometry"], sw.inputs["True"])
    nt.links.new(sw.outputs["Output"], out_n.inputs["Volume"])
    return nt


def get_or_create_native_volume_polish_group(
    name: str = "PG Native Volume Polish",
) -> bpy.types.NodeTree:
    """Native Blender 5.3 OpenVDB GridMean + GridPrune + StoreNamedGrid polish sub-group."""
    node_kind = "NATIVE_VOLUME_POLISH"
    nt = bpy.data.node_groups.get(name)
    if _tree_has_sockets(
        nt,
        (
            "Volume",
            "Density Grid",
            "Flame Grid",
            "Enable Native Polish",
            "Smooth Width",
            "Smooth Iterations",
            "Prune Threshold",
            "Material",
        ),
        ("Volume", "Density Grid", "Flame Grid"),
    ):
        if nt is not None and not getattr(nt, "description", ""):
            tt.apply_tree_tooltips(nt, node_kind)
        return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    nt.nodes.clear()
    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]

    sn._ensure_socket(nt, "Volume", "INPUT", "NodeSocketGeometry", node_kind=node_kind)
    sn._ensure_socket(nt, "Density Grid", "INPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Flame Grid", "INPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Enable Native Polish", "INPUT", "NodeSocketBool", False, node_kind=node_kind)
    sn._ensure_socket(nt, "Smooth Width", "INPUT", "NodeSocketInt", 1, 1, 4, node_kind=node_kind)
    sn._ensure_socket(nt, "Smooth Iterations", "INPUT", "NodeSocketInt", 1, 1, 4, node_kind=node_kind)
    sn._ensure_socket(nt, "Prune Threshold", "INPUT", "NodeSocketFloat", 0.004, 0.0, 0.1, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Material", "INPUT", "NodeSocketMaterial", sb.get_or_create_pyro_material(), node_kind=node_kind
    )
    sn._ensure_socket(nt, "Volume", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)
    sn._ensure_socket(nt, "Density Grid", "OUTPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Flame Grid", "OUTPUT", "NodeSocketFloat", node_kind=node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-520, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (640, 0)

    mean_d = nt.nodes.new("GeometryNodeGridMean")
    mean_d.location = (-220, 140)
    nt.links.new(in_n.outputs["Density Grid"], mean_d.inputs["Grid"])
    nt.links.new(in_n.outputs["Smooth Width"], mean_d.inputs["Width"])
    nt.links.new(in_n.outputs["Smooth Iterations"], mean_d.inputs["Iterations"])

    prune_d = nt.nodes.new("GeometryNodeGridPrune")
    prune_d.location = (-20, 140)
    prune_d.inputs["Mode"].default_value = "Threshold"
    nt.links.new(mean_d.outputs["Grid"], prune_d.inputs["Grid"])
    nt.links.new(in_n.outputs["Prune Threshold"], prune_d.inputs["Threshold"])

    mean_f = nt.nodes.new("GeometryNodeGridMean")
    mean_f.location = (-220, -100)
    nt.links.new(in_n.outputs["Flame Grid"], mean_f.inputs["Grid"])
    nt.links.new(in_n.outputs["Smooth Width"], mean_f.inputs["Width"])
    nt.links.new(in_n.outputs["Smooth Iterations"], mean_f.inputs["Iterations"])

    prune_f = nt.nodes.new("GeometryNodeGridPrune")
    prune_f.location = (-20, -100)
    prune_f.inputs["Mode"].default_value = "Threshold"
    nt.links.new(mean_f.outputs["Grid"], prune_f.inputs["Grid"])
    nt.links.new(in_n.outputs["Prune Threshold"], prune_f.inputs["Threshold"])

    sng_d = nt.nodes.new("GeometryNodeStoreNamedGrid")
    sng_d.data_type = "FLOAT"
    sng_d.location = (180, 140)
    sng_d.inputs["Name"].default_value = "density"
    nt.links.new(in_n.outputs["Volume"], sng_d.inputs["Volume"])
    nt.links.new(prune_d.outputs["Grid"], sng_d.inputs["Grid"])

    sng_f = nt.nodes.new("GeometryNodeStoreNamedGrid")
    sng_f.data_type = "FLOAT"
    sng_f.location = (180, -40)
    sng_f.inputs["Name"].default_value = "flame"
    nt.links.new(sng_d.outputs["Volume"], sng_f.inputs["Volume"])
    nt.links.new(prune_f.outputs["Grid"], sng_f.inputs["Grid"])

    mat_n = nt.nodes.new("GeometryNodeSetMaterial")
    mat_n.location = (360, 60)
    nt.links.new(sng_f.outputs["Volume"], mat_n.inputs["Geometry"])
    nt.links.new(in_n.outputs["Material"], mat_n.inputs["Material"])

    sw_vol = nt.nodes.new("GeometryNodeSwitch")
    sw_vol.input_type = "GEOMETRY"
    sw_vol.location = (500, 120)
    nt.links.new(in_n.outputs["Enable Native Polish"], sw_vol.inputs["Switch"])
    nt.links.new(in_n.outputs["Volume"], sw_vol.inputs["False"])
    nt.links.new(mat_n.outputs["Geometry"], sw_vol.inputs["True"])

    sw_dg = nt.nodes.new("GeometryNodeSwitch")
    sw_dg.input_type = "FLOAT"
    sw_dg.location = (500, -40)
    nt.links.new(in_n.outputs["Enable Native Polish"], sw_dg.inputs["Switch"])
    nt.links.new(in_n.outputs["Density Grid"], sw_dg.inputs["False"])
    nt.links.new(prune_d.outputs["Grid"], sw_dg.inputs["True"])

    sw_fg = nt.nodes.new("GeometryNodeSwitch")
    sw_fg.input_type = "FLOAT"
    sw_fg.location = (500, -180)
    nt.links.new(in_n.outputs["Enable Native Polish"], sw_fg.inputs["Switch"])
    nt.links.new(in_n.outputs["Flame Grid"], sw_fg.inputs["False"])
    nt.links.new(prune_f.outputs["Grid"], sw_fg.inputs["True"])

    nt.links.new(sw_vol.outputs["Output"], out_n.inputs["Volume"])
    nt.links.new(sw_dg.outputs["Output"], out_n.inputs["Density Grid"])
    nt.links.new(sw_fg.outputs["Output"], out_n.inputs["Flame Grid"])
    return nt


def get_or_create_native_sparks_group(name: str = "PG Native Sparks & Embers") -> bpy.types.NodeTree:
    """Native Blender GN fluid-velocity-advected sparks & ember streak instancing sub-group."""
    node_kind = "NATIVE_SPARKS"
    nt = bpy.data.node_groups.get(name)
    has_iface = _tree_has_sockets(
        nt,
        ("Points", "Enable Sparks", "Sparks Density", "Spark Size", "Spark Streak", "Sparks Material"),
        ("Geometry",),
    )
    if has_iface and nt is not None and nt.nodes.get("PG_SparksParityV2") is not None:
        if not getattr(nt, "description", ""):
            tt.apply_tree_tooltips(nt, node_kind)
        return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    nt.nodes.clear()
    if not has_iface:
        nt.interface.clear()

    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]

    ember_mat = sb.get_or_create_ember_material("PG_EmberGlow_Mat")
    if not has_iface:
        sn._ensure_socket(nt, "Points", "INPUT", "NodeSocketGeometry", node_kind=node_kind)
        sn._ensure_socket(nt, "Enable Sparks", "INPUT", "NodeSocketBool", False, node_kind=node_kind)
        sn._ensure_socket(nt, "Sparks Density", "INPUT", "NodeSocketFloat", 12.0, 0.0, 100.0, node_kind=node_kind)
        sn._ensure_socket(nt, "Spark Size", "INPUT", "NodeSocketFloat", 0.005, 0.001, 0.25, node_kind=node_kind)
        sn._ensure_socket(nt, "Spark Streak", "INPUT", "NodeSocketFloat", 2.2, 0.0, 8.0, node_kind=node_kind)
        sn._ensure_socket(nt, "Sparks Material", "INPUT", "NodeSocketMaterial", ember_mat, node_kind=node_kind)
        sn._ensure_socket(nt, "Geometry", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)
    else:
        tt.apply_tree_tooltips(nt, node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-600, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (680, 0)

    prob = _new_math(nt, "MULTIPLY", (-380, 60))
    prob.use_clamp = True
    prob.inputs[1].default_value = 0.01
    nt.links.new(in_n.outputs["Sparks Density"], prob.inputs[0])

    rand_sel = nt.nodes.new("FunctionNodeRandomValue")
    rand_sel.data_type = "BOOLEAN"
    rand_sel.location = (-200, 60)
    rand_sel.inputs["Seed"].default_value = 42
    nt.links.new(prob.outputs["Value"], rand_sel.inputs["Probability"])

    temp_attr = nt.nodes.new("GeometryNodeInputNamedAttribute")
    temp_attr.data_type = "FLOAT"
    temp_attr.location = (-400, -40)
    temp_attr.inputs["Name"].default_value = "pg_temp"

    hot_cmp = _new_math(nt, "GREATER_THAN", (-200, -40))
    hot_cmp.inputs[1].default_value = 0.18
    nt.links.new(temp_attr.outputs["Attribute"], hot_cmp.inputs[0])

    sel_and = nt.nodes.new("FunctionNodeBooleanMath")
    sel_and.operation = "AND"
    sel_and.location = (-20, 40)
    nt.links.new(rand_sel.outputs["Value"], sel_and.inputs[0])
    nt.links.new(hot_cmp.outputs["Value"], sel_and.inputs[1])

    vel_attr = nt.nodes.new("GeometryNodeInputNamedAttribute")
    vel_attr.data_type = "FLOAT_VECTOR"
    vel_attr.location = (-400, -200)
    vel_attr.inputs["Name"].default_value = "pg_vel"

    align_rot = nt.nodes.new("FunctionNodeAlignRotationToVector")
    align_rot.axis = "Z"
    align_rot.location = (-160, -200)
    nt.links.new(vel_attr.outputs["Attribute"], align_rot.inputs["Vector"])

    vel_len = _new_vec_math(nt, "LENGTH", (-220, -340))
    nt.links.new(vel_attr.outputs["Attribute"], vel_len.inputs[0])

    streak_gain = _new_math(nt, "MULTIPLY", (-100, -380))
    streak_gain.inputs[1].default_value = 0.48
    nt.links.new(in_n.outputs["Spark Streak"], streak_gain.inputs[0])

    streak_ma = _new_math(nt, "MULTIPLY_ADD", (40, -340))
    streak_ma.inputs[2].default_value = 1.0
    nt.links.new(vel_len.outputs["Value"], streak_ma.inputs[0])
    nt.links.new(streak_gain.outputs["Value"], streak_ma.inputs[1])

    streak_cap = _new_math(nt, "MINIMUM", (160, -340))
    streak_cap.inputs[1].default_value = 5.5
    nt.links.new(streak_ma.outputs["Value"], streak_cap.inputs[0])

    comb_xyz = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_xyz.location = (280, -340)
    comb_xyz.inputs["X"].default_value = 0.30
    comb_xyz.inputs["Y"].default_value = 0.30
    nt.links.new(streak_cap.outputs["Value"], comb_xyz.inputs["Z"])

    ico = nt.nodes.new("GeometryNodeMeshIcoSphere")
    ico.location = (-160, 200)
    ico.inputs["Subdivisions"].default_value = 1
    nt.links.new(in_n.outputs["Spark Size"], ico.inputs["Radius"])

    rand_scale = nt.nodes.new("FunctionNodeRandomValue")
    rand_scale.data_type = "FLOAT"
    rand_scale.location = (40, -160)
    rand_scale.inputs["Min"].default_value = 0.45
    rand_scale.inputs["Max"].default_value = 1.05
    rand_scale.inputs["Seed"].default_value = 7

    scale_vec = _new_vec_math(nt, "SCALE", (380, -240))
    nt.links.new(comb_xyz.outputs["Vector"], scale_vec.inputs[0])
    nt.links.new(rand_scale.outputs["Value"], scale_vec.inputs["Scale"])

    inst = nt.nodes.new("GeometryNodeInstanceOnPoints")
    inst.name = "PG_SparksParityV2"
    inst.location = (260, 60)
    nt.links.new(in_n.outputs["Points"], inst.inputs["Points"])
    nt.links.new(sel_and.outputs["Boolean"], inst.inputs["Selection"])
    nt.links.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    nt.links.new(align_rot.outputs["Rotation"], inst.inputs["Rotation"])
    nt.links.new(scale_vec.outputs["Vector"], inst.inputs["Scale"])

    mat_sparks = nt.nodes.new("GeometryNodeSetMaterial")
    mat_sparks.location = (420, 60)
    nt.links.new(inst.outputs["Instances"], mat_sparks.inputs["Geometry"])
    nt.links.new(in_n.outputs["Sparks Material"], mat_sparks.inputs["Material"])

    sw = nt.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    sw.location = (560, 0)
    nt.links.new(in_n.outputs["Enable Sparks"], sw.inputs["Switch"])
    nt.links.new(mat_sparks.outputs["Geometry"], sw.inputs["True"])
    nt.links.new(sw.outputs["Output"], out_n.inputs["Geometry"])
    return nt


def upgrade_native_fx_groups_in_blend() -> None:
    """Upgrade saved Native Sparks & Embers sub-groups in-place preserving interface sockets & links."""
    for nt in list(bpy.data.node_groups):
        name = getattr(nt, "name", "")
        if tt.infer_node_kind_from_tree_name(name) == "NATIVE_SPARKS":
            if nt.nodes.get("PG_SparksParityV2") is None:
                get_or_create_native_sparks_group(name)


def get_or_create_native_ash_group(name: str = "PG Native Ash & Cinders") -> bpy.types.NodeTree:
    """Native Blender GN burnt-cinder & floating ash flake sub-group."""
    node_kind = "NATIVE_ASH"
    nt = bpy.data.node_groups.get(name)
    if _tree_has_sockets(
        nt,
        ("Points", "Enable Ash", "Ash Density", "Ash Size", "Ash Material"),
        ("Geometry",),
    ):
        if nt is not None and not getattr(nt, "description", ""):
            tt.apply_tree_tooltips(nt, node_kind)
        return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    nt.nodes.clear()
    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]

    ash_mat = sb.get_or_create_ash_cinder_material("PG_AshCinder_Mat")
    sn._ensure_socket(nt, "Points", "INPUT", "NodeSocketGeometry", node_kind=node_kind)
    sn._ensure_socket(nt, "Enable Ash", "INPUT", "NodeSocketBool", False, node_kind=node_kind)
    sn._ensure_socket(nt, "Ash Density", "INPUT", "NodeSocketFloat", 16.0, 0.0, 100.0, node_kind=node_kind)
    sn._ensure_socket(nt, "Ash Size", "INPUT", "NodeSocketFloat", 0.008, 0.002, 0.25, node_kind=node_kind)
    sn._ensure_socket(nt, "Ash Material", "INPUT", "NodeSocketMaterial", ash_mat, node_kind=node_kind)
    sn._ensure_socket(nt, "Geometry", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-520, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (560, 0)

    temp_attr = nt.nodes.new("GeometryNodeInputNamedAttribute")
    temp_attr.data_type = "FLOAT"
    temp_attr.location = (-360, -140)
    temp_attr.inputs["Name"].default_value = "pg_temp"

    prob = _new_math(nt, "MULTIPLY", (-300, 20))
    prob.use_clamp = True
    prob.inputs[1].default_value = 0.01
    nt.links.new(in_n.outputs["Ash Density"], prob.inputs[0])

    rand_sel = nt.nodes.new("FunctionNodeRandomValue")
    rand_sel.data_type = "BOOLEAN"
    rand_sel.location = (-120, 20)
    rand_sel.inputs["Seed"].default_value = 109
    nt.links.new(prob.outputs["Value"], rand_sel.inputs["Probability"])

    cool_cmp = _new_math(nt, "LESS_THAN", (-120, -140))
    cool_cmp.inputs[1].default_value = 0.78
    nt.links.new(temp_attr.outputs["Attribute"], cool_cmp.inputs[0])

    ash_and = nt.nodes.new("FunctionNodeBooleanMath")
    ash_and.operation = "AND"
    ash_and.location = (40, -60)
    nt.links.new(rand_sel.outputs["Value"], ash_and.inputs[0])
    nt.links.new(cool_cmp.outputs["Value"], ash_and.inputs[1])

    grid = nt.nodes.new("GeometryNodeMeshGrid")
    grid.location = (40, -220)
    grid.inputs["Vertices X"].default_value = 2
    grid.inputs["Vertices Y"].default_value = 2
    nt.links.new(in_n.outputs["Ash Size"], grid.inputs["Size X"])
    nt.links.new(in_n.outputs["Ash Size"], grid.inputs["Size Y"])

    rand_rot = nt.nodes.new("FunctionNodeRandomValue")
    rand_rot.data_type = "FLOAT_VECTOR"
    rand_rot.location = (180, -220)
    rand_rot.inputs["Min"].default_value = (-3.14, -3.14, -3.14)
    rand_rot.inputs["Max"].default_value = (3.14, 3.14, 3.14)
    rand_rot.inputs["Seed"].default_value = 13

    rand_sc = nt.nodes.new("FunctionNodeRandomValue")
    rand_sc.data_type = "FLOAT"
    rand_sc.location = (180, -80)
    rand_sc.inputs["Min"].default_value = 0.55
    rand_sc.inputs["Max"].default_value = 1.65
    rand_sc.inputs["Seed"].default_value = 29

    inst = nt.nodes.new("GeometryNodeInstanceOnPoints")
    inst.location = (220, 60)
    nt.links.new(in_n.outputs["Points"], inst.inputs["Points"])
    nt.links.new(ash_and.outputs["Boolean"], inst.inputs["Selection"])
    nt.links.new(grid.outputs["Mesh"], inst.inputs["Instance"])
    nt.links.new(rand_rot.outputs["Value"], inst.inputs["Rotation"])
    nt.links.new(rand_sc.outputs["Value"], inst.inputs["Scale"])

    mat_ash = nt.nodes.new("GeometryNodeSetMaterial")
    mat_ash.location = (360, 40)
    nt.links.new(inst.outputs["Instances"], mat_ash.inputs["Geometry"])
    nt.links.new(in_n.outputs["Ash Material"], mat_ash.inputs["Material"])

    sw = nt.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    sw.location = (480, 0)
    nt.links.new(in_n.outputs["Enable Ash"], sw.inputs["Switch"])
    nt.links.new(mat_ash.outputs["Geometry"], sw.inputs["True"])
    nt.links.new(sw.outputs["Output"], out_n.inputs["Geometry"])
    return nt


def get_or_create_native_shockwave_group(name: str = "PG Native Shockwave Ring") -> bpy.types.NodeTree:
    """Native Blender GN expanding detonation ground shockwave torus sub-group."""
    node_kind = "NATIVE_SHOCKWAVE"
    nt = bpy.data.node_groups.get(name)
    if _tree_has_sockets(
        nt,
        ("Enable Shockwave", "Shockwave Radius", "Shockwave Speed", "Shockwave Center", "Shockwave Material"),
        ("Geometry",),
    ):
        if nt is not None and not getattr(nt, "description", ""):
            tt.apply_tree_tooltips(nt, node_kind)
        return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    nt.nodes.clear()
    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]

    shock_mat = sb.get_or_create_fx_material("PG_Shockwave_Mat", (1.0, 0.68, 0.28, 1.0), strength=10.0, alpha=0.38)
    sn._ensure_socket(nt, "Enable Shockwave", "INPUT", "NodeSocketBool", False, node_kind=node_kind)
    sn._ensure_socket(nt, "Shockwave Radius", "INPUT", "NodeSocketFloat", 3.2, 0.2, 20.0, node_kind=node_kind)
    sn._ensure_socket(nt, "Shockwave Speed", "INPUT", "NodeSocketFloat", 1.2, 0.05, 8.0, node_kind=node_kind)
    sn._ensure_socket(nt, "Shockwave Center", "INPUT", "NodeSocketVector", (0.0, 0.0, 0.0), node_kind=node_kind)
    sn._ensure_socket(nt, "Shockwave Material", "INPUT", "NodeSocketMaterial", shock_mat, node_kind=node_kind)
    sn._ensure_socket(nt, "Geometry", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-560, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (760, 0)

    scene_time = nt.nodes.new("GeometryNodeInputSceneTime")
    scene_time.location = (-540, -140)

    sub1 = _new_math(nt, "SUBTRACT", (-360, -140))
    sub1.inputs[1].default_value = 1.0
    nt.links.new(scene_time.outputs["Frame"], sub1.inputs[0])

    clamp_f = _new_math(nt, "MAXIMUM", (-290, -140))
    clamp_f.inputs[1].default_value = 0.0
    nt.links.new(sub1.outputs["Value"], clamp_f.inputs[0])

    div_cycle = _new_math(nt, "DIVIDE", (-220, -140))
    div_cycle.inputs[1].default_value = 38.0
    nt.links.new(clamp_f.outputs["Value"], div_cycle.inputs[0])

    mul_spd = _new_math(nt, "MULTIPLY", (-80, -140))
    nt.links.new(div_cycle.outputs["Value"], mul_spd.inputs[0])
    nt.links.new(in_n.outputs["Shockwave Speed"], mul_spd.inputs[1])

    frac = _new_math(nt, "FRACT", (60, -140))
    nt.links.new(mul_spd.outputs["Value"], frac.inputs[0])

    rad_ma = _new_math(nt, "MULTIPLY_ADD", (200, -140))
    rad_ma.inputs[2].default_value = 0.14
    nt.links.new(frac.outputs["Value"], rad_ma.inputs[0])
    nt.links.new(in_n.outputs["Shockwave Radius"], rad_ma.inputs[1])

    ring = nt.nodes.new("GeometryNodeCurvePrimitiveCircle")
    ring.location = (220, 80)
    ring.inputs["Resolution"].default_value = 48
    nt.links.new(rad_ma.outputs["Value"], ring.inputs["Radius"])

    prof = nt.nodes.new("GeometryNodeCurvePrimitiveCircle")
    prof.location = (220, -40)
    prof.inputs["Resolution"].default_value = 6
    prof.inputs["Radius"].default_value = 0.032

    c2m = nt.nodes.new("GeometryNodeCurveToMesh")
    c2m.location = (360, 40)
    c2m.inputs["Fill Caps"].default_value = False
    nt.links.new(ring.outputs["Curve"], c2m.inputs["Curve"])
    nt.links.new(prof.outputs["Curve"], c2m.inputs["Profile Curve"])

    lift_z = _new_vec_math(nt, "ADD", (300, -300))
    lift_z.inputs[1].default_value = (0.0, 0.0, 0.04)
    nt.links.new(in_n.outputs["Shockwave Center"], lift_z.inputs[0])

    xf = nt.nodes.new("GeometryNodeTransform")
    xf.location = (440, -60)
    nt.links.new(c2m.outputs["Mesh"], xf.inputs["Geometry"])
    nt.links.new(lift_z.outputs["Vector"], xf.inputs["Translation"])

    smooth = nt.nodes.new("GeometryNodeSetShadeSmooth")
    smooth.location = (520, 40)
    nt.links.new(xf.outputs["Geometry"], smooth.inputs["Geometry"])

    mat_shock = nt.nodes.new("GeometryNodeSetMaterial")
    mat_shock.location = (580, -40)
    nt.links.new(smooth.outputs["Geometry"], mat_shock.inputs["Geometry"])
    nt.links.new(in_n.outputs["Shockwave Material"], mat_shock.inputs["Material"])

    sw = nt.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    sw.location = (660, 0)
    nt.links.new(in_n.outputs["Enable Shockwave"], sw.inputs["Switch"])
    nt.links.new(mat_shock.outputs["Geometry"], sw.inputs["True"])
    nt.links.new(sw.outputs["Output"], out_n.inputs["Geometry"])
    return nt


def get_or_create_native_flame_core_group(name: str = "PG Native Flame Core Shell") -> bpy.types.NodeTree:
    """Native Blender GN Grid-to-Mesh translucent silk-ribbon flame core sub-group."""
    node_kind = "NATIVE_FLAME_CORE"
    nt = bpy.data.node_groups.get(name)
    if _tree_has_sockets(
        nt,
        ("Flame Grid", "Flame Core Mesh", "Flame Mesh Threshold", "Core Mesh Material"),
        ("Geometry",),
    ):
        if nt is not None and not getattr(nt, "description", ""):
            tt.apply_tree_tooltips(nt, node_kind)
        return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    nt.nodes.clear()
    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]

    silk_mat = sb.get_or_create_silk_ribbon_material()
    sn._ensure_socket(nt, "Flame Grid", "INPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Flame Core Mesh", "INPUT", "NodeSocketBool", False, node_kind=node_kind)
    sn._ensure_socket(nt, "Flame Mesh Threshold", "INPUT", "NodeSocketFloat", 0.22, 0.05, 2.5, node_kind=node_kind)
    sn._ensure_socket(nt, "Core Mesh Material", "INPUT", "NodeSocketMaterial", silk_mat, node_kind=node_kind)
    sn._ensure_socket(nt, "Geometry", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-340, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (520, 0)

    g2m = nt.nodes.new("GeometryNodeGridToMesh")
    g2m.location = (-100, 60)
    g2m.inputs["Adaptivity"].default_value = 0.08
    nt.links.new(in_n.outputs["Flame Grid"], g2m.inputs["Grid"])
    nt.links.new(in_n.outputs["Flame Mesh Threshold"], g2m.inputs["Threshold"])

    smooth = nt.nodes.new("GeometryNodeSetShadeSmooth")
    smooth.location = (100, 60)
    nt.links.new(g2m.outputs["Mesh"], smooth.inputs["Geometry"])

    mat_core = nt.nodes.new("GeometryNodeSetMaterial")
    mat_core.location = (260, 60)
    nt.links.new(smooth.outputs["Geometry"], mat_core.inputs["Geometry"])
    nt.links.new(in_n.outputs["Core Mesh Material"], mat_core.inputs["Material"])

    sw = nt.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    sw.location = (400, 0)
    nt.links.new(in_n.outputs["Flame Core Mesh"], sw.inputs["Switch"])
    nt.links.new(mat_core.outputs["Geometry"], sw.inputs["True"])
    nt.links.new(sw.outputs["Output"], out_n.inputs["Geometry"])
    return nt


def _wire_native_fx_pipeline(
    nt: bpy.types.NodeTree,
    in_node: bpy.types.Node,
    solver: bpy.types.Node,
    default_mat: bpy.types.Material,
    out_node: bpy.types.Node,
    mat_socket: Optional[bpy.types.NodeSocket] = None,
) -> None:
    """Wire all native Blender sub-groups seamlessly around a `PyroSmokeFireSolverNode`."""
    frm_vol = _new_frame(nt, "Native Blender Volume & Voxelization", (0.20, 0.26, 0.34))
    frm_fx = _new_frame(nt, "Native Blender Secondary Particles & FX", (0.28, 0.22, 0.18))
    eff_mat_sock = mat_socket if mat_socket is not None else in_node.outputs.get("Material")

    g_vox = nt.nodes.new("GeometryNodeGroup")
    g_vox.node_tree = get_or_create_native_voxel_emitter_group()
    g_vox.label = "Native Voxel Preview"
    g_vox.location = (520, 360)
    g_vox.parent = frm_vol
    nt.links.new(in_node.outputs["Geometry"], g_vox.inputs["Mesh"])
    nt.links.new(in_node.outputs["Native Voxel Preview"], g_vox.inputs["Enable Preview"])
    nt.links.new(in_node.outputs["Native Preview Voxel Size"], g_vox.inputs["Voxel Size"])
    if eff_mat_sock is not None:
        nt.links.new(eff_mat_sock, g_vox.inputs["Material"])
    else:
        g_vox.inputs["Material"].default_value = default_mat

    g_pol = nt.nodes.new("GeometryNodeGroup")
    g_pol.node_tree = get_or_create_native_volume_polish_group()
    g_pol.label = "Native OpenVDB GridMean & Prune"
    g_pol.location = (520, 80)
    g_pol.parent = frm_vol
    nt.links.new(solver.outputs["Volume"], g_pol.inputs["Volume"])
    nt.links.new(solver.outputs["Density Grid"], g_pol.inputs["Density Grid"])
    nt.links.new(solver.outputs["Flame Grid"], g_pol.inputs["Flame Grid"])
    nt.links.new(in_node.outputs["Enable Native Grid Polish"], g_pol.inputs["Enable Native Polish"])
    nt.links.new(in_node.outputs["Native Smooth Width"], g_pol.inputs["Smooth Width"])
    nt.links.new(in_node.outputs["Native Smooth Iterations"], g_pol.inputs["Smooth Iterations"])
    nt.links.new(in_node.outputs["Native Prune Threshold"], g_pol.inputs["Prune Threshold"])
    if eff_mat_sock is not None:
        nt.links.new(eff_mat_sock, g_pol.inputs["Material"])
    else:
        g_pol.inputs["Material"].default_value = default_mat

    sw_base = nt.nodes.new("GeometryNodeSwitch")
    sw_base.input_type = "GEOMETRY"
    sw_base.location = (520, 560)
    nt.links.new(in_node.outputs["Keep Base Mesh"], sw_base.inputs["Switch"])
    nt.links.new(in_node.outputs["Geometry"], sw_base.inputs["True"])

    g_sparks = nt.nodes.new("GeometryNodeGroup")
    g_sparks.node_tree = get_or_create_native_sparks_group()
    g_sparks.label = "Native Sparks & Embers"
    g_sparks.location = (520, -220)
    g_sparks.parent = frm_fx
    nt.links.new(solver.outputs["Sparks"], g_sparks.inputs["Points"])
    nt.links.new(in_node.outputs["Enable Sparks"], g_sparks.inputs["Enable Sparks"])
    nt.links.new(in_node.outputs["Sparks Density"], g_sparks.inputs["Sparks Density"])
    nt.links.new(in_node.outputs["Spark Size"], g_sparks.inputs["Spark Size"])
    nt.links.new(in_node.outputs["Spark Streak"], g_sparks.inputs["Spark Streak"])
    nt.links.new(in_node.outputs["Sparks Material"], g_sparks.inputs["Sparks Material"])

    g_ash = nt.nodes.new("GeometryNodeGroup")
    g_ash.node_tree = get_or_create_native_ash_group()
    g_ash.label = "Native Ash & Cinders"
    g_ash.location = (520, -440)
    g_ash.parent = frm_fx
    nt.links.new(solver.outputs["Sparks"], g_ash.inputs["Points"])
    nt.links.new(in_node.outputs["Enable Ash"], g_ash.inputs["Enable Ash"])
    nt.links.new(in_node.outputs["Ash Density"], g_ash.inputs["Ash Density"])
    nt.links.new(in_node.outputs["Ash Size"], g_ash.inputs["Ash Size"])
    nt.links.new(in_node.outputs["Ash Material"], g_ash.inputs["Ash Material"])

    g_shock = nt.nodes.new("GeometryNodeGroup")
    g_shock.node_tree = get_or_create_native_shockwave_group()
    g_shock.label = "Native Shockwave Ring"
    g_shock.location = (520, -660)
    g_shock.parent = frm_fx
    nt.links.new(in_node.outputs["Enable Shockwave"], g_shock.inputs["Enable Shockwave"])
    nt.links.new(in_node.outputs["Shockwave Radius"], g_shock.inputs["Shockwave Radius"])
    nt.links.new(in_node.outputs["Shockwave Speed"], g_shock.inputs["Shockwave Speed"])
    if "Shockwave Center" in in_node.outputs and "Shockwave Center" in g_shock.inputs:
        nt.links.new(in_node.outputs["Shockwave Center"], g_shock.inputs["Shockwave Center"])
    nt.links.new(in_node.outputs["Shockwave Material"], g_shock.inputs["Shockwave Material"])

    g_core = nt.nodes.new("GeometryNodeGroup")
    g_core.node_tree = get_or_create_native_flame_core_group()
    g_core.label = "Native Flame Core Shell"
    g_core.location = (520, -880)
    g_core.parent = frm_vol
    nt.links.new(g_pol.outputs["Flame Grid"], g_core.inputs["Flame Grid"])
    nt.links.new(in_node.outputs["Flame Core Mesh"], g_core.inputs["Flame Core Mesh"])
    nt.links.new(in_node.outputs["Flame Mesh Threshold"], g_core.inputs["Flame Mesh Threshold"])
    nt.links.new(in_node.outputs["Core Mesh Material"], g_core.inputs["Core Mesh Material"])

    for grp_node, g_kind in (
        (g_vox, "NATIVE_VOXEL_EMITTER"),
        (g_pol, "NATIVE_VOLUME_POLISH"),
        (g_sparks, "NATIVE_SPARKS"),
        (g_ash, "NATIVE_ASH"),
        (g_shock, "NATIVE_SHOCKWAVE"),
        (g_core, "NATIVE_FLAME_CORE"),
    ):
        tt.sync_node_instance_socket_tooltips(grp_node, node_kind=g_kind)

    join = nt.nodes.new("GeometryNodeJoinGeometry")
    join.location = (920, 40)
    for out_sock in (
        sw_base.outputs["Output"],
        g_vox.outputs["Volume"],
        g_pol.outputs["Volume"],
        g_core.outputs["Geometry"],
        g_shock.outputs["Geometry"],
        g_sparks.outputs["Geometry"],
        g_ash.outputs["Geometry"],
    ):
        nt.links.new(out_sock, join.inputs["Geometry"])

    xf_out = nt.nodes.new("GeometryNodeTransform")
    xf_out.location = (1120, 40)
    nt.links.new(join.outputs["Geometry"], xf_out.inputs["Geometry"])
    nt.links.new(in_node.outputs["Output Scale"], xf_out.inputs["Scale"])

    nt.links.new(xf_out.outputs["Geometry"], out_node.inputs["Geometry"])
    nt.links.new(solver.outputs["Sparks"], out_node.inputs["Sparks"])
    nt.links.new(g_pol.outputs["Density Grid"], out_node.inputs["Density Grid"])
    nt.links.new(g_pol.outputs["Flame Grid"], out_node.inputs["Flame Grid"])
    nt.links.new(solver.outputs["Temperature Grid"], out_node.inputs["Temperature Grid"])
    if "Rest Grid" in out_node.inputs and "Rest Grid" in solver.outputs:
        nt.links.new(solver.outputs["Rest Grid"], out_node.inputs["Rest Grid"])


def _add_shared_fx_interface(
    nt: bpy.types.NodeTree,
    default_mat: bpy.types.Material,
    include_solver_inputs: bool,
    node_kind: Optional[str] = None,
) -> None:
    ember_mat = sb.get_or_create_ember_material("PG_EmberGlow_Mat")
    ash_mat = sb.get_or_create_ash_cinder_material("PG_AshCinder_Mat")
    shock_mat = sb.get_or_create_fx_material("PG_Shockwave_Mat", (1.0, 0.68, 0.28, 1.0), strength=10.0, alpha=0.38)
    silk_mat = sb.get_or_create_silk_ribbon_material()

    sn._ensure_socket(nt, "Geometry", "INPUT", "NodeSocketGeometry", node_kind=node_kind)

    if include_solver_inputs:
        spec_map = {nm: (stype, dval, mn, mx) for nm, stype, dval, mn, mx in sn._SOLVER_INPUT_SPECS}
        for panel_title, default_closed, names in sn._SOLVER_PANEL_LAYOUT:
            pnl = nt.interface.new_panel(panel_title, default_closed=default_closed)
            pdesc = tt.get_panel_description(panel_title)
            if pdesc and hasattr(pnl, "description"):
                pnl.description = pdesc
            for nm in names:
                stype, dval, mn, mx = spec_map[nm]
                eff_def = default_mat if (nm == "Material" and dval is None) else dval
                sn._ensure_socket(nt, nm, "INPUT", stype, eff_def, mn, mx, parent=pnl, node_kind=node_kind)

    vol_title = "Native Blender Volume & Voxelization"
    pnl_vol = nt.interface.new_panel(vol_title, default_closed=True)
    if hasattr(pnl_vol, "description"):
        pnl_vol.description = tt.get_panel_description(vol_title)
    sn._ensure_socket(nt, "Native Voxel Preview", "INPUT", "NodeSocketBool", False, parent=pnl_vol, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Native Preview Voxel Size", "INPUT", "NodeSocketFloat", 0.08, 0.01, 1.0, parent=pnl_vol, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Enable Native Grid Polish", "INPUT", "NodeSocketBool", False, parent=pnl_vol, node_kind=node_kind
    )
    sn._ensure_socket(nt, "Native Smooth Width", "INPUT", "NodeSocketInt", 1, 1, 4, parent=pnl_vol, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Native Smooth Iterations", "INPUT", "NodeSocketInt", 1, 1, 4, parent=pnl_vol, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Native Prune Threshold", "INPUT", "NodeSocketFloat", 0.004, 0.0, 0.1, parent=pnl_vol, node_kind=node_kind
    )

    fx_title = "Particles & FX"
    pnl_fx = nt.interface.new_panel(fx_title, default_closed=True)
    if hasattr(pnl_fx, "description"):
        pnl_fx.description = tt.get_panel_description(fx_title)
    sn._ensure_socket(nt, "Keep Base Mesh", "INPUT", "NodeSocketBool", False, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(nt, "Enable Sparks", "INPUT", "NodeSocketBool", False, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Sparks Density", "INPUT", "NodeSocketFloat", 12.0, 0.0, 100.0, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Spark Size", "INPUT", "NodeSocketFloat", 0.005, 0.001, 0.25, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Spark Streak", "INPUT", "NodeSocketFloat", 2.2, 0.0, 8.0, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Sparks Material", "INPUT", "NodeSocketMaterial", ember_mat, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(nt, "Enable Ash", "INPUT", "NodeSocketBool", False, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Ash Density", "INPUT", "NodeSocketFloat", 16.0, 0.0, 100.0, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(nt, "Ash Size", "INPUT", "NodeSocketFloat", 0.008, 0.002, 0.25, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(nt, "Ash Material", "INPUT", "NodeSocketMaterial", ash_mat, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(nt, "Enable Shockwave", "INPUT", "NodeSocketBool", False, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Shockwave Radius", "INPUT", "NodeSocketFloat", 3.2, 0.2, 20.0, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Shockwave Speed", "INPUT", "NodeSocketFloat", 1.2, 0.05, 8.0, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Shockwave Center", "INPUT", "NodeSocketVector", (0.0, 0.0, 0.0), parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Shockwave Material", "INPUT", "NodeSocketMaterial", shock_mat, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(nt, "Flame Core Mesh", "INPUT", "NodeSocketBool", False, parent=pnl_fx, node_kind=node_kind)
    sn._ensure_socket(
        nt, "Flame Mesh Threshold", "INPUT", "NodeSocketFloat", 0.22, 0.05, 2.5, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Core Mesh Material", "INPUT", "NodeSocketMaterial", silk_mat, parent=pnl_fx, node_kind=node_kind
    )
    sn._ensure_socket(
        nt, "Output Scale", "INPUT", "NodeSocketVector", (1.0, 1.0, 1.0), parent=pnl_fx, node_kind=node_kind
    )

    sn._ensure_socket(nt, "Geometry", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)
    sn._ensure_socket(nt, "Sparks", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)
    sn._ensure_socket(nt, "Density Grid", "OUTPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Flame Grid", "OUTPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Temperature Grid", "OUTPUT", "NodeSocketFloat", node_kind=node_kind)
    sn._ensure_socket(nt, "Rest Grid", "OUTPUT", "NodeSocketVector", node_kind=node_kind)


def get_or_create_smoke_fire_sim_group(name: str = "Smoke & Fire Simulation") -> bpy.types.NodeTree:
    """Build or return master `Smoke & Fire Simulation` GN group with Solver Core + Native Blender FX sub-groups."""
    node_kind = "SMOKE_FIRE_SIM_GROUP"
    nt = bpy.data.node_groups.get(name)
    if nt is None or nt.users > 0 or len(nt.nodes) > 0:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    else:
        nt.nodes.clear()
        nt.interface.clear()

    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]
    default_mat = sb.get_or_create_pyro_material()
    _add_shared_fx_interface(nt, default_mat, include_solver_inputs=True, node_kind=node_kind)

    in_node = nt.nodes.new("NodeGroupInput")
    in_node.location = (-360, 0)

    frm_core = _new_frame(nt, "Core C++20 Sparse-Tile Solver", (0.28, 0.16, 0.16))
    solver = nt.nodes.new("PyroSmokeFireSolverNode")
    solver.location = (60, 0)
    solver.parent = frm_core

    for nm, _stype, _dval, _mn, _mx in sn._SOLVER_INPUT_SPECS:
        if nm in solver.inputs and nm in in_node.outputs:
            nt.links.new(in_node.outputs[nm], solver.inputs[nm])

    out_node = nt.nodes.new("NodeGroupOutput")
    out_node.location = (1340, 40)
    _wire_native_fx_pipeline(nt, in_node, solver, default_mat, out_node)
    return nt


def get_or_create_modular_pyro_group(
    name: str = "Smoke & Fire Modular Pipeline",
) -> bpy.types.NodeTree:
    """Build a Houdini-style pre-wired node network using all 6 separate Pyro module nodes + Solver + Native Blender FX."""
    node_kind = "MODULAR_PYRO_PIPELINE"
    nt = bpy.data.node_groups.get(name)
    if nt is None or nt.users > 0 or len(nt.nodes) > 0:
        nt = bpy.data.node_groups.new(name=name, type="GeometryNodeTree")
    else:
        nt.nodes.clear()
        nt.interface.clear()

    if hasattr(nt, "description"):
        nt.description = tt.NODE_DESCRIPTIONS[node_kind]
    default_mat = sb.get_or_create_pyro_material()
    _add_shared_fx_interface(nt, default_mat, include_solver_inputs=False, node_kind=node_kind)

    in_node = nt.nodes.new("NodeGroupInput")
    in_node.location = (-1320, 0)

    frm_mod = _new_frame(nt, "Modular Houdini Pyro Nodes", (0.18, 0.22, 0.28))
    mod_src = nt.nodes.new("PyroSourceNode")
    mod_src.location = (-1040, 80)
    mod_src.parent = frm_mod

    mod_cmb = nt.nodes.new("PyroCombustionNode")
    mod_cmb.location = (-800, 80)
    mod_cmb.parent = frm_mod

    mod_shp = nt.nodes.new("PyroShapingNode")
    mod_shp.location = (-560, 80)
    mod_shp.parent = frm_mod

    mod_frc = nt.nodes.new("PyroForcesNode")
    mod_frc.location = (-320, 80)
    mod_frc.parent = frm_mod

    mod_dom = nt.nodes.new("PyroDomainNode")
    mod_dom.location = (-80, 80)
    mod_dom.parent = frm_mod

    mod_lk = nt.nodes.new("PyroLookDevNode")
    mod_lk.location = (-80, -340)
    mod_lk.parent = frm_mod
    if "Material" in mod_lk.inputs:
        mod_lk.inputs["Material"].default_value = default_mat

    nt.links.new(mod_src.outputs["Pyro Modules"], mod_cmb.inputs["Pyro Modules"])
    nt.links.new(mod_cmb.outputs["Pyro Modules"], mod_shp.inputs["Pyro Modules"])
    nt.links.new(mod_shp.outputs["Pyro Modules"], mod_frc.inputs["Pyro Modules"])
    nt.links.new(mod_frc.outputs["Pyro Modules"], mod_dom.inputs["Pyro Modules"])
    nt.links.new(mod_dom.outputs["Pyro Modules"], mod_lk.inputs["Pyro Modules"])

    frm_core = _new_frame(nt, "Core C++20 Sparse-Tile Solver", (0.28, 0.16, 0.16))
    solver = nt.nodes.new("PyroSmokeFireSolverNode")
    solver.location = (180, 0)
    solver.parent = frm_core
    nt.links.new(mod_lk.outputs["Pyro Modules"], solver.inputs["Pyro Modules"])
    if "Material" in solver.inputs and "Material" in mod_lk.outputs:
        nt.links.new(mod_lk.outputs["Material"], solver.inputs["Material"])

    out_node = nt.nodes.new("NodeGroupOutput")
    out_node.location = (1380, 40)
    _wire_native_fx_pipeline(
        nt,
        in_node,
        solver,
        default_mat,
        out_node,
        mat_socket=mod_lk.outputs.get("Material"),
    )
    return nt

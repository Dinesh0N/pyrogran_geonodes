"""Modular Houdini-style Geometry Node modules for the Smoke & Fire Solver."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple

import bpy

from . import tooltips as tt


_ADVECTION_ITEMS = (
    ("MACCORMACK", "MacCormack (Balanced Real-Time)", "2nd-order error-corrected MacCormack advection"),
    ("SEMI_LAGRANGIAN", "Semi-Lagrangian (Ultra-Fast)", "1st-order unconditional fast transport"),
    ("BFECC", "BFECC (Sharp Edge Conservation)", "Back-and-forth error compensation advection"),
    ("ADVECTION_REFLECTION", "Advection-Reflection (Covector)", "Two-half-step circulation preserving transport"),
)

_COMBUSTION_ITEMS = (
    ("STANDARD", "Standard Burn", "Fast temperature-triggered Houdini pyro reaction"),
    ("ARRHENIUS", "Arrhenius Fuel-Oxygen", "Temperature- & oxygen-gated reaction with soot starvation"),
    ("FEDKIW_FRONT", "Fedkiw Sharp Flame-Front", "High-contrast contour ignition & rapid thermal core"),
)


_SHAPE_ITEMS = (
    ("AUTO", "Shape: Auto (From Effect)", "Use shape from active effect preset"),
    ("SPHERE", "Shape: Smooth Sphere", "Classic spherical plume / fireball"),
    ("BOX", "Shape: Wide Box / Line", "Wide horizontal ignition bed"),
    ("RING", "Shape: Hollow Ring", "Hollow circular fire ring"),
    ("BIG_FIRE", "Shape: Triple-Lobe Blaze", "Wide multi-lobe flame base"),
    ("SHOCKWAVE", "Shape: Flat Radial Ring", "Floor-hugging shockwave ring"),
    ("BURST_SPIKY", "Shape: Starburst Tendrils", "Radial spiky blast fingers"),
    ("NUCLEAR", "Shape: Mushroom Cap+Stem", "Vertical stem + wide toroidal cap"),
)

_FLAME_COLOR_ITEMS = (
    ("BLACKBODY", "Fire: Natural Gold / Orange", "Natural wood / campfire gradient"),
    ("INFERNO", "Fire: Inferno Silk-Ribbon", "Translucent layered yellow-gold fire ribbons"),
    ("BIG_FIRE", "Fire: Big Fire (Crispy Blaze)", "Shredded high-contrast flame with soot pockets"),
    ("FIREBALL", "Fire: Pyro Bake Fireball", "Cauliflower fireball with volcanic ember soot"),
    ("PYRO_COLUMN", "Fire: Pyro Column", "Deep crimson wisps to rich fiery orange"),
    ("SHOCKWAVE", "Fire: Dusty Blast Shockwave", "Ochre-grey dusty shockwave with glowing crevices"),
    ("NEON_PINK", "Smoke: Neon Pink", "Thick velvety magenta-pink billows"),
    ("IMPLOSION", "Fire: Implosion Violet-Cyan", "Electric violet-blue suction core"),
    ("CURVE_FIRE", "Fire: Curve Path Trail", "Smooth luminous gold-amber-crimson curve stream"),
    ("SURFACE_BURN", "Fire: Surface Spread Blaze", "Wood/structural ignition glow with thick ash smoke"),
    ("DUAL_PLASMA", "Fire: Dual-Fuel Plasma", "Super-hot cyan-white core shifting into violet"),
    ("CANDLE", "Fire: Candle Warm Amber", "Steady warm yellow flame"),
    ("BLUE", "Fire: Electric Blue (Gas)", "Propane / Bunsen burner cyan-blue flame"),
    ("JET", "Fire: Afterburner Blue -> Orange", "Jet exhaust white-cyan core to orange tail"),
    ("GREEN", "Fire: Emerald Chemical", "Copper / boric acid green flame"),
    ("PURPLE", "Fire: Violet Plasma", "Potassium / plasma purple flame"),
    ("WHITE_HOT", "Fire: Magnesium White-Hot", "Blinding high-temperature white fire"),
    ("NUCLEAR", "Fire: Atomic Fireball", "Blinding thermonuclear white-gold core & charcoal ash"),
    ("HEAVY_SMOKE", "Smoke: Heavy Charcoal Black", "Zero-fire thick billowing black/grey industrial smoke"),
    ("STEAM_WHITE", "Smoke: Clean White Steam", "Zero-fire crisp luminous white vapor"),
    ("COOL_FOG", "Smoke: Icy Dry-Ice Fog", "Zero-fire cool dense pale cyan floor fog"),
    ("SIGNAL_CRIMSON", "Smoke: Crimson Flare", "Zero-fire bright crimson-orange signal smoke"),
    ("SIGNAL_TEAL", "Smoke: Emerald Teal Flare", "Zero-fire bright teal-emerald signal smoke"),
)

ADVECTION_ENUM_TO_INT = {
    "SEMI_LAGRANGIAN": 0,
    "MACCORMACK": 1,
    "BFECC": 2,
    "ADVECTION_REFLECTION": 3,
}

COMBUSTION_ENUM_TO_INT = {
    "STANDARD": 0,
    "ARRHENIUS": 1,
    "FEDKIW_FRONT": 2,
}


_MODULE_TYPE_MAP = {
    "PyroSourceNode": "SOURCE",
    "PyroCombustionNode": "COMBUSTION",
    "PyroShapingNode": "SHAPING",
    "PyroForcesNode": "FORCES",
    "PyroDomainNode": "DOMAIN",
    "PyroLookDevNode": "LOOKDEV",
}


def _find_sock(nt: bpy.types.NodeTree, name: str, in_out: str) -> Optional[Any]:
    for item in nt.interface.items_tree:
        if getattr(item, "item_type", "SOCKET") == "SOCKET" and getattr(item, "in_out", None) == in_out:
            if item.name == name:
                return item
    return None


def _add_sock(
    nt: bpy.types.NodeTree,
    name: str,
    in_out: str,
    socket_type: str,
    default: Any = None,
    min_value: Any = None,
    max_value: Any = None,
    parent: Optional[Any] = None,
    description: Optional[str] = None,
    node_kind: Optional[str] = None,
) -> Any:
    sock = _find_sock(nt, name, in_out)
    if sock is None:
        kwargs: Dict[str, Any] = {"name": name, "in_out": in_out, "socket_type": socket_type}
        if parent is not None:
            kwargs["parent"] = parent
        sock = nt.interface.new_socket(**kwargs)
    if default is not None and hasattr(sock, "default_value"):
        sock.default_value = default
    if min_value is not None and hasattr(sock, "min_value"):
        sock.min_value = min_value
    if max_value is not None and hasattr(sock, "max_value"):
        sock.max_value = max_value
    desc = description if description is not None else tt.get_socket_description(name, in_out, node_kind)
    if desc and hasattr(sock, "description"):
        sock.description = desc
    return sock


def _make_passthrough_tree(
    prefix: str,
    uid: str,
    panels_and_specs: List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]],
    extra_outputs: Tuple[Tuple[str, str], ...] = (),
    node_kind: Optional[str] = None,
) -> bpy.types.NodeTree:
    tname = f".PG_Mod_{prefix}_{uid}"
    nt = bpy.data.node_groups.get(tname)
    if nt is not None and len(nt.nodes) > 0:
        req_in = ["Pyro Modules"] + [nm for _, _, specs in panels_and_specs for nm, *_ in specs]
        req_out = ["Pyro Modules"] + [oname for oname, _ in extra_outputs]
        if all(_find_sock(nt, nm, "INPUT") is not None for nm in req_in) and all(
            _find_sock(nt, onm, "OUTPUT") is not None for onm in req_out
        ):
            if not getattr(nt, "description", ""):
                tt.apply_tree_tooltips(nt, node_kind)
            return nt
    if nt is None:
        nt = bpy.data.node_groups.new(name=tname, type="GeometryNodeTree")
    nt.nodes.clear()
    # Preserve existing interface sockets when rebuilding so external links remain intact

    if node_kind and hasattr(nt, "description"):
        nt.description = tt.get_node_description(node_kind)

    _add_sock(nt, "Pyro Modules", "INPUT", "NodeSocketGeometry", node_kind=node_kind)
    _add_sock(nt, "Pyro Modules", "OUTPUT", "NodeSocketGeometry", node_kind=node_kind)
    for oname, otype in extra_outputs:
        _add_sock(nt, oname, "OUTPUT", otype, node_kind=node_kind)

    in_n = nt.nodes.new("NodeGroupInput")
    in_n.location = (-240, 0)
    out_n = nt.nodes.new("NodeGroupOutput")
    out_n.location = (240, 0)

    store_types = {
        "NodeSocketFloat": "FLOAT",
        "NodeSocketInt": "INT",
        "NodeSocketVector": "FLOAT_VECTOR",
        "NodeSocketBool": "BOOLEAN",
    }
    cur_geom = in_n.outputs["Pyro Modules"]

    for panel_title, default_closed, specs in panels_and_specs:
        pnl = None
        for item in nt.interface.items_tree:
            if getattr(item, "item_type", "") == "PANEL" and item.name == panel_title:
                pnl = item
                break
        if pnl is None:
            pnl = nt.interface.new_panel(panel_title, default_closed=default_closed)
        pdesc = tt.get_panel_description(panel_title)
        if pdesc and hasattr(pnl, "description"):
            pnl.description = pdesc
        for idx, (nm, stype, dval, mn, mx) in enumerate(specs):
            _add_sock(nt, nm, "INPUT", stype, dval, mn, mx, parent=pnl, node_kind=node_kind)
            val_sock = in_n.outputs[nm]
            if stype == "NodeSocketObject":
                oi = nt.nodes.new("GeometryNodeObjectInfo")
                oi.location = (-40, -140 - idx * 36)
                nt.links.new(val_sock, oi.inputs["Object"])
                val_sock = oi.outputs["Location"]
                dt_u = "FLOAT_VECTOR"
            elif stype == "NodeSocketCollection":
                ci = nt.nodes.new("GeometryNodeCollectionInfo")
                ci.location = (-120, -140 - idx * 36)
                nt.links.new(val_sock, ci.inputs["Collection"])
                ds = nt.nodes.new("GeometryNodeAttributeDomainSize")
                ds.component = "INSTANCES"
                ds.location = (-20, -140 - idx * 36)
                nt.links.new(ci.outputs["Instances"], ds.inputs["Geometry"])
                val_sock = ds.outputs["Instance Count"]
                dt_u = "INT"
            elif stype == "NodeSocketMaterial":
                continue
            else:
                dt_u = store_types[stype]

            st = nt.nodes.new("GeometryNodeStoreNamedAttribute")
            st.data_type = dt_u
            st.domain = "POINT"
            st.location = (20 + idx * 24, 0)
            st.inputs["Name"].default_value = ".pgm_" + nm.lower().replace(" ", "_")
            st.inputs["Selection"].default_value = False
            nt.links.new(cur_geom, st.inputs["Geometry"])
            nt.links.new(val_sock, st.inputs["Value"])
            cur_geom = st.outputs["Geometry"]

    nt.links.new(cur_geom, out_n.inputs["Pyro Modules"])
    for oname, _otype in extra_outputs:
        if oname in in_n.outputs and oname in out_n.inputs:
            nt.links.new(in_n.outputs[oname], out_n.inputs[oname])
    return nt


def _on_mod_prop_update(self: Any, context: Any) -> None:
    scene = getattr(context, "scene", None) or (bpy.data.scenes[0] if bpy.data.scenes else None)
    if scene is not None:
        from . import solver_node as sn
        # Reset downstream solver state so enum changes (advection/combustion/shape) re-sim cleanly
        try:
            owner_tree = getattr(self, "id_data", None)
            if owner_tree is not None:
                for n in owner_tree.nodes:
                    if getattr(n, "bl_idname", "") == "PyroSmokeFireSolverNode":
                        uid = getattr(n, "solver_uid", "")
                        if uid:
                            sn._reset_solver_state_for_uid(uid)
        except Exception:
            pass
        sn._on_frame_change_post(scene)


class _PyroModuleBase(bpy.types.GeometryNodeCustomGroup):
    """Base class for clean, Principled-style collapsible Houdini Pyro modules."""

    bl_width_default = 215.0

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return []

    def _prefix(self) -> str:
        return "MOD"

    def _extra_outputs(self) -> Tuple[Tuple[str, str], ...]:
        return ()

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.24, 0.24, 0.28)

    def init(self, context) -> None:
        uid = uuid.uuid4().hex[:8]
        self.use_custom_color = True
        self.color = self._color_rgb()
        self.node_tree = _make_passthrough_tree(
            self._prefix(),
            uid,
            self._build_specs(),
            extra_outputs=self._extra_outputs(),
            node_kind=self.bl_idname,
        )
        tt.sync_node_instance_socket_tooltips(self, node_kind=self.bl_idname)

    def copy(self, node) -> None:
        self.use_custom_color = getattr(node, "use_custom_color", True)
        self.color = tuple(getattr(node, "color", self._color_rgb()))
        src_tree = getattr(node, "node_tree", None)
        if src_tree is not None:
            new_tree = src_tree.copy()
            new_tree.name = f".PG_Mod_{self._prefix()}_{uuid.uuid4().hex[:8]}"
            self.node_tree = new_tree
        else:
            self.init(None)
        for prop in ("shape_mode", "combustion_mode", "advection_mode", "flame_color"):
            if hasattr(node, prop) and hasattr(self, prop):
                try:
                    setattr(self, prop, getattr(node, prop))
                except Exception:
                    pass
        for s_in in getattr(node, "inputs", ()):
            dst = self.inputs.get(s_in.name)
            if dst is not None and hasattr(s_in, "default_value") and hasattr(dst, "default_value"):
                try:
                    dst.default_value = s_in.default_value
                except Exception:
                    pass
        tt.sync_node_instance_socket_tooltips(self, node_kind=self.bl_idname)

    def draw_buttons(self, context, layout) -> None:
        # Keep module canvas pure and aligned with Blender's Design System (Principled BSDF look)
        pass

    def draw_buttons_ext(self, context, layout) -> None:
        layout.use_property_split = True
        layout.use_property_decorate = False
        self.draw_sidebar(context, layout)

    def draw_sidebar(self, context, layout) -> None:
        pass


class PyroSourceNode(_PyroModuleBase):
    """Houdini-style Pyro Source emitter & fuel injection module."""

    bl_idname = "PyroSourceNode"
    bl_label = "Pyro Source"
    bl_description = tt.NODE_DESCRIPTIONS["PyroSourceNode"]
    bl_icon = "PARTICLES"

    shape_mode: bpy.props.EnumProperty(
        name="Shape Mode",
        description="Override emitter plume silhouette without changing other settings",
        items=_SHAPE_ITEMS,
        default="AUTO",
        update=_on_mod_prop_update,
    )

    def _prefix(self) -> str:
        return "SRC"

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.36, 0.22, 0.14)

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return [
            (
                "Emitter Targets",
                False,
                [
                    ("Emitter", "NodeSocketObject", None, None, None),
                    ("Emitter Collection", "NodeSocketCollection", None, None, None),
                    ("Custom Mesh Shape", "NodeSocketBool", False, None, None),
                ],
            ),
            (
                "Emission & Timing",
                False,
                [
                    ("Emitter Velocity", "NodeSocketVector", (0.0, 0.0, 2.4), None, None),
                    ("Mesh Velocity Mult", "NodeSocketFloat", 1.0, 0.0, 3.0),
                    ("Fuel Rate", "NodeSocketFloat", 2.4, 0.0, 10.0),
                    ("Smoke Density", "NodeSocketFloat", 1.6, 0.0, 10.0),
                ],
            ),
            (
                "Bursts & Pulses",
                True,
                [
                    ("Burst Frames", "NodeSocketInt", 0, 0, 300),
                    ("Pulse Interval", "NodeSocketInt", 0, 0, 300),
                ],
            ),
        ]

    def draw_sidebar(self, context, layout) -> None:
        layout.prop(self, "shape_mode", text="Shape Override")


class PyroCombustionNode(_PyroModuleBase):
    """Houdini-style Pyro Combustion kinetics, burn, expansion & fire spread module."""

    bl_idname = "PyroCombustionNode"
    bl_label = "Pyro Combustion"
    bl_description = tt.NODE_DESCRIPTIONS["PyroCombustionNode"]
    bl_icon = "FORCE_TURBULENCE"

    combustion_mode: bpy.props.EnumProperty(
        name="Combustion Model",
        description="Reaction math controlling how fuel ignites with temperature and oxygen",
        items=_COMBUSTION_ITEMS,
        default="STANDARD",
        update=_on_mod_prop_update,
    )

    def _prefix(self) -> str:
        return "CMB"

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.40, 0.18, 0.14)

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return [
            (
                "Reaction Kinetics",
                False,
                [
                    ("Burn Rate", "NodeSocketFloat", 1.6, 0.05, 10.0),
                    ("Flame Temp", "NodeSocketFloat", 2650.0, 200.0, 4000.0),
                    ("Flame Expansion", "NodeSocketFloat", 0.35, -3.5, 10.0),
                    ("Oxygen Rate", "NodeSocketFloat", 1.0, 0.1, 3.0),
                    ("Premixed Blue Base", "NodeSocketFloat", 0.35, 0.0, 2.0),
                    ("Fire Puffing", "NodeSocketFloat", 0.35, 0.0, 2.0),
                ],
            ),
            (
                "Cooling & Dissipation",
                True,
                [
                    ("Cooling", "NodeSocketFloat", 0.89, 0.50, 1.0),
                    ("Cooling Shrinkage", "NodeSocketFloat", 0.45, 0.0, 1.0),
                    ("Dissipation", "NodeSocketFloat", 0.985, 0.80, 1.0),
                    ("Thermal Diffusion", "NodeSocketFloat", 0.22, 0.0, 1.0),
                    ("Radiative Heat", "NodeSocketFloat", 0.25, 0.0, 2.0),
                ],
            ),
            (
                "Surface Ignition",
                True,
                [
                    ("Fire Spread", "NodeSocketFloat", 0.0, 0.0, 5.0),
                    ("Ignition Temp", "NodeSocketFloat", 580.0, 350.0, 1800.0),
                    ("Surface Fuel", "NodeSocketFloat", 3.2, 0.2, 12.0),
                ],
            ),
        ]

    def draw_sidebar(self, context, layout) -> None:
        layout.prop(self, "combustion_mode", text="Reaction Model")


class PyroShapingNode(_PyroModuleBase):
    """Houdini-style Micro-Solvers, Advection schemes, Wavelet & Curl Turbulence module."""

    bl_idname = "PyroShapingNode"
    bl_label = "Pyro Shaping & Algorithms"
    bl_description = tt.NODE_DESCRIPTIONS["PyroShapingNode"]
    bl_icon = "MOD_WARP"

    advection_mode: bpy.props.EnumProperty(
        name="Advection Algorithm",
        description="Fluid transport method balancing speed against sharp swirl detail",
        items=_ADVECTION_ITEMS,
        default="MACCORMACK",
        update=_on_mod_prop_update,
    )

    def _prefix(self) -> str:
        return "SHP"

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.18, 0.28, 0.38)

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return [
            (
                "Vorticity & Curl",
                False,
                [
                    ("Vorticity", "NodeSocketFloat", 4.8, 0.0, 15.0),
                    ("Baroclinic Torque", "NodeSocketFloat", 1.0, 0.0, 4.0),
                    ("Turbulence", "NodeSocketFloat", 2.4, 0.0, 10.0),
                    ("Wavelet Detail", "NodeSocketFloat", 0.8, 0.0, 4.0),
                ],
            ),
            (
                "Pyro Micro-Solvers",
                True,
                [
                    ("Disturbance", "NodeSocketFloat", 0.0, 0.0, 10.0),
                    ("Advection Reflection", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("Shredding", "NodeSocketFloat", 0.0, 0.0, 5.0),
                    ("Viscosity", "NodeSocketFloat", 0.0, 0.0, 1.0),
                    ("Air Drag", "NodeSocketFloat", 0.35, 0.0, 5.0),
                ],
            ),
            (
                "Contour & Smoothing",
                True,
                [
                    ("Flame Curl Detail", "NodeSocketFloat", 1.0, 0.1, 4.0),
                    ("Flame Sharpness", "NodeSocketFloat", 1.0, 0.25, 3.0),
                    ("Volume Smoothness", "NodeSocketFloat", 0.14, 0.0, 1.0),
                ],
            ),
        ]

    def draw_sidebar(self, context, layout) -> None:
        layout.prop(self, "advection_mode", text="Transport Method")


class PyroForcesNode(_PyroModuleBase):
    """Buoyancy, Wind, Shape Steering & Curve Path Follow force module."""

    bl_idname = "PyroForcesNode"
    bl_label = "Pyro Forces & Curve"
    bl_description = tt.NODE_DESCRIPTIONS["PyroForcesNode"]
    bl_icon = "FORCE_WIND"

    def _prefix(self) -> str:
        return "FRC"

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.18, 0.34, 0.26)

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return [
            (
                "Buoyancy & Wind",
                False,
                [
                    ("Buoyancy", "NodeSocketFloat", 3.2, -5.0, 20.0),
                    ("Smoke Gravity", "NodeSocketFloat", 0.10, -5.0, 10.0),
                    ("Wind Force", "NodeSocketVector", (0.0, 0.0, 0.0), None, None),
                    ("Wind Noise Scale", "NodeSocketFloat", 2.0, 0.15, 8.0),
                ],
            ),
            (
                "Plume Shaping",
                True,
                [
                    ("Flame Height", "NodeSocketFloat", 1.0, 0.15, 4.0),
                    ("Flame Taper", "NodeSocketFloat", 0.35, -1.0, 1.5),
                    ("Flame Spread", "NodeSocketFloat", 0.0, -1.0, 2.0),
                    ("Axis Swirl", "NodeSocketFloat", 0.0, -10.0, 10.0),
                ],
            ),
            (
                "Curve Path Guide",
                True,
                [
                    ("Guide Curve", "NodeSocketObject", None, None, None),
                    ("Curve Flow Speed", "NodeSocketFloat", 4.5, 0.0, 20.0),
                    ("Curve Suction", "NodeSocketFloat", 5.5, 0.0, 20.0),
                    ("Curve Radius", "NodeSocketFloat", 0.42, 0.05, 3.0),
                    ("Curve Swirl", "NodeSocketFloat", 1.8, -10.0, 10.0),
                    ("Curve Travel Speed", "NodeSocketFloat", 0.0, 0.0, 5.0),
                    ("Emit Along Curve", "NodeSocketBool", False, None, None),
                ],
            ),
        ]


class PyroDomainNode(_PyroModuleBase):
    """Domain-less sparse voxel grid sizing, world-space floor, colliders & pressure module."""

    bl_idname = "PyroDomainNode"
    bl_label = "Pyro Grid & Colliders"
    bl_description = tt.NODE_DESCRIPTIONS["PyroDomainNode"]
    bl_icon = "GRID"

    def _prefix(self) -> str:
        return "DOM"

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.28, 0.24, 0.36)

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return [
            (
                "Domain-Less Sparse Grid",
                False,
                [
                    ("Voxel Size", "NodeSocketFloat", 0.06, 0.002, 0.5),
                    ("Grid Padding", "NodeSocketInt", 8, 4, 32),
                    ("Max Grid Extent", "NodeSocketInt", 128, 32, 256),
                    ("Upres 2x", "NodeSocketBool", False, None, None),
                    ("Sparse Active Tiles", "NodeSocketBool", True, None, None),
                ],
            ),
            (
                "Collision Objects",
                True,
                [
                    ("Collider", "NodeSocketObject", None, None, None),
                    ("Collider Collection", "NodeSocketCollection", None, None, None),
                    ("Close Floor", "NodeSocketBool", False, None, None),
                    ("Floor Z", "NodeSocketFloat", 0.0, -1000.0, 1000.0),
                ],
            ),
            (
                "Pressure & Flow Maps",
                True,
                [
                    ("Dual-Rest Flow", "NodeSocketBool", True, None, None),
                    ("Pressure Iterations", "NodeSocketInt", 2, 1, 8),
                    ("Time Scale", "NodeSocketFloat", 1.0, 0.05, 4.0),
                ],
            ),
        ]


class PyroLookDevNode(_PyroModuleBase):
    """Photorealistic Blackbody & Smoke Shader Look-Dev + Auto Fire Light module."""

    bl_idname = "PyroLookDevNode"
    bl_label = "Pyro Look-Dev"
    bl_description = tt.NODE_DESCRIPTIONS["PyroLookDevNode"]
    bl_icon = "MATERIAL"

    flame_color: bpy.props.EnumProperty(
        name="Flame / Smoke Style",
        description="Overrides flame blackbody or pure zero-fire smoke color palette",
        items=_FLAME_COLOR_ITEMS,
        default="BLACKBODY",
        update=_on_mod_prop_update,
    )

    def _prefix(self) -> str:
        return "LKD"

    def _extra_outputs(self) -> Tuple[Tuple[str, str], ...]:
        return (("Material", "NodeSocketMaterial"),)

    def _color_rgb(self) -> Tuple[float, float, float]:
        return (0.36, 0.28, 0.16)

    def _build_specs(self) -> List[Tuple[str, bool, List[Tuple[str, str, Any, Any, Any]]]]:
        return [
            (
                "Emission & Blackbody",
                False,
                [
                    ("Fire Mult", "NodeSocketFloat", 1.0, 0.05, 10.0),
                    ("Blackbody Blend", "NodeSocketFloat", 0.16, 0.0, 1.0),
                    ("Heat Tint", "NodeSocketFloat", 0.0, -0.5, 0.5),
                    ("Pyro Detail Scale", "NodeSocketFloat", 1.0, 0.2, 4.0),
                ],
            ),
            (
                "Smoke & Scattering",
                True,
                [
                    ("Smoke Mult", "NodeSocketFloat", 1.0, 0.05, 5.0),
                    ("Smoke Tint", "NodeSocketVector", (1.0, 1.0, 1.0), 0.0, 1.0),
                    ("Shadow Tint", "NodeSocketVector", (0.34, 0.34, 0.38), 0.0, 1.0),
                    ("Anisotropy", "NodeSocketFloat", 0.28, -0.85, 0.85),
                ],
            ),
            (
                "Lights & Material",
                True,
                [
                    ("Auto Fire Light", "NodeSocketBool", False, None, None),
                    ("Fire Light Strength", "NodeSocketFloat", 120.0, 0.0, 2000.0),
                    ("Material", "NodeSocketMaterial", None, None, None),
                ],
            ),
        ]

    def draw_sidebar(self, context, layout) -> None:
        layout.prop(self, "flame_color", text="Spectral Style")


def collect_modular_overrides(
    solver_node: bpy.types.Node,
    wrapper_stack: Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...],
    mod: Optional[bpy.types.Modifier],
    top_tree: Optional[bpy.types.NodeTree],
    iface_map: Optional[Dict[str, str]],
    link_maps: Optional[Dict[int, Dict[int, List[Any]]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Walk upstream from `Pyro Modules` socket and gather physics & look-dev overrides."""
    from . import solver_node as sn

    phys_overrides: Dict[str, Any] = {}
    lookdev_overrides: Dict[str, Any] = {}

    mod_sock = solver_node.inputs.get("Pyro Modules")
    if mod_sock is None or not mod_sock.is_linked:
        return phys_overrides, lookdev_overrides

    if link_maps is None:
        link_maps = {}

    visited: set[int] = set()
    ordered_modules: List[bpy.types.Node] = []

    def _walk(sock: bpy.types.NodeSocket, depth: int = 0, cur_stack: Tuple[Tuple[bpy.types.Node, bpy.types.NodeTree], ...] = wrapper_stack) -> None:
        if depth > 24:
            return
        snode = sock.node
        lmap = sn._get_tree_link_map(getattr(snode, "id_data", None), link_maps) if snode is not None else None
        links = lmap.get(sock.as_pointer(), ()) if lmap is not None else sock.links
        for lk in links:
            fn = lk.from_node
            if fn.bl_idname == "NodeReroute":
                in_s = fn.inputs.get("Input") or (fn.inputs[0] if len(fn.inputs) > 0 else None)
                if in_s is not None and in_s.is_linked:
                    _walk(in_s, depth + 1, cur_stack)
                continue
            if fn.bl_idname == "NodeGroupInput" and cur_stack:
                parent_node, _parent_tree = cur_stack[-1]
                from_name = lk.from_socket.name if getattr(lk, "from_socket", None) is not None else ""
                p_in = parent_node.inputs.get(from_name)
                if p_in is not None and p_in.is_linked:
                    _walk(p_in, depth + 1, cur_stack[:-1])
                continue
            ptr = fn.as_pointer()
            if ptr in visited:
                continue
            visited.add(ptr)
            # First follow upstream inputs so downstream overrides take priority cleanly
            for inp_nm in ("Pyro Modules", "Geometry"):
                in_s = fn.inputs.get(inp_nm)
                if in_s is not None and in_s.is_linked:
                    _walk(in_s, depth + 1, cur_stack)
            if fn.bl_idname in _MODULE_TYPE_MAP:
                ordered_modules.append(fn)

    _walk(mod_sock, 0, wrapper_stack)

    for mnode in ordered_modules:
        mtype = _MODULE_TYPE_MAP[mnode.bl_idname]
        # Note: inside modular group we pass empty wrapper_stack or resolve relative to solver's owner tree
        own_tree = getattr(mnode, "id_data", top_tree)
        own_stack = () if own_tree == top_tree else wrapper_stack

        def _val(name: str, default: Any = None, _mn: Any = mnode, _os: Any = own_stack) -> Any:
            s = _mn.inputs.get(name)
            if s is None:
                return default
            res = sn._resolve_socket_value(
                _mn,
                name,
                _os,
                mod,
                top_tree,
                iface_map=iface_map,
                link_maps=link_maps,
            )
            return default if res is None else res

        if mtype == "SOURCE":
            for nm in (
                "Emitter",
                "Emitter Collection",
                "Custom Mesh Shape",
                "Emitter Velocity",
                "Mesh Velocity Mult",
                "Fuel Rate",
                "Smoke Density",
                "Burst Frames",
                "Pulse Interval",
            ):
                phys_overrides[nm] = _val(nm)
            if getattr(mnode, "shape_mode", "AUTO") != "AUTO":
                lookdev_overrides["shape_mode"] = mnode.shape_mode
        elif mtype == "COMBUSTION":
            for nm in (
                "Burn Rate",
                "Flame Temp",
                "Flame Expansion",
                "Oxygen Rate",
                "Premixed Blue Base",
                "Fire Puffing",
                "Cooling",
                "Cooling Shrinkage",
                "Dissipation",
                "Thermal Diffusion",
                "Radiative Heat",
                "Fire Spread",
                "Ignition Temp",
                "Surface Fuel",
            ):
                phys_overrides[nm] = _val(nm)
            cm = getattr(mnode, "combustion_mode", "STANDARD")
            phys_overrides["Combustion Mode"] = COMBUSTION_ENUM_TO_INT.get(cm, 0)
        elif mtype == "SHAPING":
            for nm in (
                "Vorticity",
                "Baroclinic Torque",
                "Turbulence",
                "Wavelet Detail",
                "Disturbance",
                "Advection Reflection",
                "Shredding",
                "Viscosity",
                "Air Drag",
                "Flame Curl Detail",
                "Flame Sharpness",
                "Volume Smoothness",
            ):
                phys_overrides[nm] = _val(nm)
            am = getattr(mnode, "advection_mode", "MACCORMACK")
            phys_overrides["Advection Mode"] = ADVECTION_ENUM_TO_INT.get(am, 1)
        elif mtype == "FORCES":
            for nm in (
                "Buoyancy",
                "Smoke Gravity",
                "Wind Force",
                "Wind Noise Scale",
                "Flame Height",
                "Flame Taper",
                "Flame Spread",
                "Axis Swirl",
                "Guide Curve",
                "Curve Flow Speed",
                "Curve Suction",
                "Curve Radius",
                "Curve Swirl",
                "Curve Travel Speed",
                "Emit Along Curve",
            ):
                phys_overrides[nm] = _val(nm)
        elif mtype == "DOMAIN":
            for nm in (
                "Voxel Size",
                "Grid Padding",
                "Max Grid Extent",
                "Upres 2x",
                "Sparse Active Tiles",
                "Collider",
                "Collider Collection",
                "Close Floor",
                "Floor Z",
                "Dual-Rest Flow",
                "Pressure Iterations",
                "Time Scale",
            ):
                phys_overrides[nm] = _val(nm)
        elif mtype == "LOOKDEV":
            for nm in ("Auto Fire Light", "Fire Light Strength"):
                phys_overrides[nm] = _val(nm)
            mat_v = _val("Material", None)
            if mat_v is not None:
                phys_overrides["Material"] = mat_v
            lookdev_overrides["flame_color"] = getattr(mnode, "flame_color", "BLACKBODY")
            lookdev_overrides["fire_multiplier"] = _val("Fire Mult", 1.0)
            lookdev_overrides["smoke_opacity"] = _val("Smoke Mult", 1.0)
            lookdev_overrides["fire_temp_shift"] = _val("Heat Tint", 0.0)
            st = _val("Smoke Tint", (1.0, 1.0, 1.0))
            lookdev_overrides["smoke_tint"] = (
                tuple(float(v) for v in st[:3])
                if hasattr(st, "__len__") and len(st) >= 3
                else (1.0, 1.0, 1.0)
            )
            lookdev_overrides["blackbody_blend"] = _val("Blackbody Blend", 0.16)
            sht = _val("Shadow Tint", (0.34, 0.34, 0.38))
            lookdev_overrides["shadow_tint"] = (
                tuple(float(v) for v in sht[:3])
                if hasattr(sht, "__len__") and len(sht) >= 3
                else (0.34, 0.34, 0.38)
            )
            lookdev_overrides["anisotropy"] = _val("Anisotropy", 0.28)
            lookdev_overrides["pyro_detail_scale"] = _val("Pyro Detail Scale", 1.0)

    return phys_overrides, lookdev_overrides


MODULE_CLASSES = (
    PyroSourceNode,
    PyroCombustionNode,
    PyroShapingNode,
    PyroForcesNode,
    PyroDomainNode,
    PyroLookDevNode,
)


def register_pyro_modules() -> None:
    for cls in MODULE_CLASSES:
        bpy.utils.register_class(cls)


def unregister_pyro_modules() -> None:
    for cls in reversed(MODULE_CLASSES):
        bpy.utils.unregister_class(cls)

"""Concise, plain-English hover tooltips for all Pyro Solver nodes, sockets, panels, and menus."""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

try:
    import bpy
except ImportError:  # pragma: no cover - allows standalone AST/tooltip unit tests without Blender
    bpy = None  # type: ignore[assignment]


_NUMERIC_SUFFIX_RE = re.compile(r"\.\d{3,}$")


NODE_DESCRIPTIONS: Dict[str, str] = {
    "PyroSmokeFireSolverNode": (
        "Core C++20 domain-less voxel fluid solver; simulates unbounded fire, smoke, heat, and sparks in real time."
    ),
    "SMOKE_FIRE_SIM_GROUP": (
        "All-in-one setup combining the Pyro Solver with Native Blender volume polish, sparks, ash, and FX."
    ),
    "MODULAR_PYRO_PIPELINE": (
        "Pre-wired Houdini-style chain of all 6 Pyro modules feeding the Solver and Native FX."
    ),
    "PyroSourceNode": (
        "Sets emitter meshes, fuel/smoke rates, velocity, and bursts; chain into Pyro Modules."
    ),
    "PyroCombustionNode": (
        "Controls burn rate, flame heat, expansion, cooling, and fire spread; chain into Pyro Modules."
    ),
    "PyroShapingNode": (
        "Shapes turbulence, vorticity, advection method, shredding, and smoothing; chain into Pyro Modules."
    ),
    "PyroForcesNode": (
        "Drives buoyancy, gravity, wind, plume taper/swirl, and curve following; chain into Pyro Modules."
    ),
    "PyroDomainNode": (
        "Sets voxel size, dynamic sparse grid padding, colliders, floor plane, and time scale; chain into Pyro Modules."
    ),
    "PyroLookDevNode": (
        "Overrides flame palette, brightness, smoke tint, scattering, and fire light; chain into Pyro Modules."
    ),
    "NATIVE_VOXEL_EMITTER": (
        "Previews a mesh as a Blender voxel density volume via Mesh to Density Grid."
    ),
    "NATIVE_VOLUME_POLISH": (
        "Smooths and cleans solver Density/Flame grids via OpenVDB Grid Mean and Grid Prune."
    ),
    "NATIVE_SPARKS": (
        "Instances glowing velocity-streaked ember sparks onto fluid-advected solver points."
    ),
    "NATIVE_ASH": (
        "Instances dark floating ash flakes onto cooler solver points outside the flame core."
    ),
    "NATIVE_SHOCKWAVE": (
        "Generates a looping expanding blast ring mesh across the ground plane."
    ),
    "NATIVE_FLAME_CORE": (
        "Converts the hot Flame Grid into a smooth translucent ribbon shell via Grid to Mesh."
    ),
}


VIEWPORT_MODE_DESCRIPTIONS: Dict[str, str] = {
    "GPU_QUALITY": "Full-res Vulkan/OpenGL 3D GPU raymarcher for sharp real-time viewport previews.",
    "BALANCED": "Full-res Vulkan/OpenGL 3D GPU raymarcher for sharp real-time viewport previews.",
    "GPU_60FPS": "Fast 0.6x GPU raymarcher in Material/Rendered shading for maximum real-time 60 FPS playback.",
    "ULTRA_60FPS": "Fast 0.6x GPU raymarcher in Material/Rendered shading for maximum real-time 60 FPS playback.",
    "CINEMA": "Full native Geometry Nodes OpenVDB volume for EEVEE/Cycles look-dev and renders.",
}


PANEL_DESCRIPTIONS: Dict[str, str] = {
    # PyroSmokeFireSolverNode & Smoke & Fire Simulation panels
    "Modules & Sources": "Connect modular Pyro chains and control fuel, smoke, velocity, and burst injection.",
    "Grid & Colliders": "Domain-less voxel size, sparse grid padding, colliders, world floor, and simulation timing.",
    "Combustion": "Ignition, burn speed, flame heat, expansion, cooling, and surface fire spread.",
    "Shaping & Algorithms": "Advection scheme, curl/vorticity breakup, shredding, drag, and grid smoothing.",
    "Forces & Curve": "Buoyancy, smoke weight, wind turbulence, plume silhouette, and curve path steering.",
    "Look-Dev & Cache": "Auto fire light, RAM/disk frame caching, and volumetric shader assignment.",
    # Modular Pyro nodes (Pyro*Node) panels
    "Emitter Targets": "Objects, collections, and custom-mesh voxelization mode for emission.",
    "Emission & Timing": "Initial launch velocity, fuel quantity, and smoke density per frame.",
    "Bursts & Pulses": "Limit emission to initial frames or repeat in periodic timed pulses.",
    "Reaction Kinetics": "Fuel reaction speed, flame Kelvin heat, expansion force, and puffing.",
    "Cooling & Dissipation": "How quickly flames cool, shrink, fade out, and radiate heat.",
    "Surface Ignition": "Thermal fire propagation across adjacent fuel surfaces.",
    "Vorticity & Curl": "Fine rotational eddies, thermal torque, and multi-scale wavelet turbulence.",
    "Pyro Micro-Solvers": "Secondary detail disruption, flame tearing, fluid thickness, and drag.",
    "Contour & Smoothing": "Shader flame edge crispness, curl sharpness, and volume filtering.",
    "Buoyancy & Wind": "Vertical heat lift, cool soot sink, and gusting wind forces.",
    "Plume Shaping": "Overall flame height, tip taper, width spread, and spiral twist.",
    "Curve Path Guide": "Pull, travel, and swirl fire or smoke smoothly along a Curve object.",
    "Domain-Less Sparse Grid": "Physical voxel size, automatic sparse grid padding, max extent, and 2x upres.",
    "Collision Objects": "Solid obstacle meshes/collections and optional world-space floor collider.",
    "Pressure & Flow Maps": "Multigrid pressure passes, dual-rest UV flow tracking, and time scale.",
    "Emission & Blackbody": "Fire brightness multiplier, Kelvin mix, heat shift, and detail frequency.",
    "Smoke & Scattering": "Smoke opacity multiplier, albedo tint, shadow absorption, and light anisotropy.",
    "Lights & Material": "Auto-tracked dynamic fire light and volume shader material override.",
    # Master group extra FX panels
    "Native Blender Volume & Voxelization": (
        "Blender 5.3 native mesh-to-volume preview and OpenVDB Grid Mean / Prune smoothing."
    ),
    "Particles & FX": "Secondary sparks, ash flakes, shockwave ring, flame core shell, and output scaling.",
}


INPUT_SOCKET_DESCRIPTIONS: Dict[str, str] = {
    # Core I/O & Modular chaining
    "Geometry": "Input mesh; auto-used as emitter geometry when Emitter object is unset.",
    "Pyro Modules": "Chain upstream Pyro module nodes here to override solver physics or look-dev.",
    # Modules & Sources
    "Emitter": "Mesh object emitting fire and smoke (falls back to modifier host if empty).",
    "Emitter Collection": "Emit fire and smoke from every mesh inside this collection.",
    "Custom Mesh Shape": "Voxelize exact emitter triangles instead of a fast bounding shape (slower).",
    "Emitter Velocity": "Initial XYZ launch speed (m/s) pushing fresh fuel and smoke.",
    "Mesh Velocity Mult": "Scales motion velocity inherited from moving emitter objects; 0 ignores motion.",
    "Fuel Rate": "Fuel injected per step; higher values create larger, brighter flames (0 = smoke only).",
    "Smoke Density": "Smoke/soot emitted per step; higher values make clouds thicker and darker.",
    "Burst Frames": "Stop emitting after this many frames (0 = continuous emission forever).",
    "Pulse Interval": "Repeat emission bursts every N frames (0 = no repeating pulses).",
    # Grid & Colliders (Domain-Less)
    "Voxel Size": "Physical voxel cell size in meters; smaller sharpens detail automatically without a domain box.",
    "Grid Padding": "Extra empty voxels kept around active smoke and fire so plumes grow freely without clipping.",
    "Max Grid Extent": "Maximum voxel span per axis for real-time speed; active grid still tracks emitters anywhere.",
    "Upres 2x": "Doubles display voxel grid detail via 2x wavelet refinement for crisp close-up fire.",
    "Collider": "Solid obstacle object that deflects fire, smoke, and sparks cleanly.",
    "Collider Collection": "Collection of solid obstacle meshes that block and divert the flow.",
    "Close Floor": "Enables an impermeable world-space floor collider at Floor Z so fire spreads outward on impact.",
    "Floor Z": "World-space Z elevation (meters) of the solid floor plane when Close Floor is enabled.",
    "Sparse Active Tiles": "Skips empty voxels so simulation stays fast without changing physics.",
    "Dual-Rest Flow": "Advects dual texture coordinates through velocity for non-swimming shader noise.",
    "Pressure Iterations": "Multigrid pressure passes per step; higher values enforce cleaner flow around obstacles.",
    "Time Scale": "Simulation speed multiplier (1.0 = normal, <1.0 slow-motion, >1.0 fast-forward).",
    # Combustion
    "Combustion Mode": "Reaction solver: 0 Standard, 1 Arrhenius (oxygen-gated), 2 Fedkiw sharp flame front.",
    "Burn Rate": "Fraction of fuel ignited per step; lower keeps unburnt fuel rising longer before flashing.",
    "Flame Temp": "Peak reaction temperature (Kelvin); hotter values burn whiter and rise faster.",
    "Flame Expansion": "Outward blast pressure from burning fuel; negative values pull an implosion inward.",
    "Oxygen Rate": "Oxygen supply multiplier for Arrhenius mode; low values starve tall flames cleanly.",
    "Premixed Blue Base": "Adds an ultra-hot cyan-blue combustion zone near the fuel base (0 disables).",
    "Fire Puffing": "Periodic rhythmic flame surging at the base; 0 gives steady laminar burning.",
    "Cooling": "Heat retained each frame (0.5-1.0); lower values cool flames quickly into smoke.",
    "Cooling Shrinkage": "Narrows cooling upper flames into crisp tapering tongues and ribbons (0 = off).",
    "Dissipation": "Smoke kept each frame (0.8-1.0); lower fades smoke quickly, 1.0 lingers long.",
    "Thermal Diffusion": "Spreads heat outward to nearby voxels; softens harsh temperature gradients.",
    "Radiative Heat": "Extra cooling loss from intense hot flames radiating energy away.",
    "Fire Spread": "Speed heat creeps across nearby surface fuel for creeping ignition (0 = off).",
    "Ignition Temp": "Minimum Kelvin temperature required before surface fuel catches fire.",
    "Surface Fuel": "Available fuel supply along burning surfaces before charring out.",
    # Shaping & Algorithms
    "Advection Mode": "Transport math: 0 fast, 1 MacCormack balanced, 2 BFECC sharp, 3 Covector crisp swirls.",
    "Vorticity": "Boosts small spinning fluid eddies so flat plumes curl into natural billows.",
    "Baroclinic Torque": "Creates natural roll where hot rising gas shears against cooler dense air.",
    "Turbulence": "Multi-scale curl-noise stirring added to velocity for lively turbulent motion.",
    "Wavelet Detail": "Synthesizes fine sub-grid wisps on high-resolution flames without blurring.",
    "Disturbance": "Random thermal kicks breaking smooth fireballs into rugged pyro pockets.",
    "Advection Reflection": "Preserves crisp vortex rings by reflecting half-step velocity errors.",
    "Shredding": "Tears slow and fast flame sheets apart along heat gradients for jagged tongues.",
    "Viscosity": "Fluid thickness damping velocity; higher values give thick syrupy rolling clouds.",
    "Air Drag": "Slows high-speed jets and explosions cleanly against surrounding still air.",
    "Flame Curl Detail": "Frequency multiplier for small shader curls distorting the flame edge.",
    "Flame Sharpness": "Tightens flame contrast; higher makes sharper edges, lower makes softer glow.",
    "Volume Smoothness": "Softens boxy voxel corners for silky fire ribbons (0 keeps raw grid detail).",
    # Forces & Curve
    "Buoyancy": "Upward lift per degree of heat; higher shoots tall narrow flames, 0 disables lift.",
    "Smoke Gravity": "Downward weight pulling cool soot and cold fog toward the floor.",
    "Wind Force": "Constant XYZ directional wind pushing fire and smoke across the scene.",
    "Wind Noise Scale": "Gust variation multiplier breaking steady wind into natural breezes.",
    "Flame Height": "Vertical stretch bias scaling how tall active flames reach before cooling.",
    "Flame Taper": "Pinches flame width inward toward the top (positive narrows tips, negative widens).",
    "Flame Spread": "Radial push broadening or narrowing the rising plume column.",
    "Axis Swirl": "Spins velocity smoothly around vertical center (positive CCW, negative CW).",
    "Guide Curve": "Blender Curve object whose spline guides and pulls fire and smoke.",
    "Curve Flow Speed": "Target speed pushing fluid along the curve tangent from start to end.",
    "Curve Suction": "Inward pull keeping fire and smoke tightly hugged inside Curve Radius.",
    "Curve Radius": "Capture tube radius around the curve where flow and suction forces act.",
    "Curve Swirl": "Twists fluid helically around the curve path as it travels.",
    "Curve Travel Speed": "Slides the emission point along the curve over time (0 stays fixed).",
    "Emit Along Curve": "Injects fuel and smoke along the entire curve length instead of only the start.",
    # Look-Dev & Cache (Solver & Modules)
    "Auto Fire Light": "Creates a dynamic Point Light that follows the brightest flame center and flickers.",
    "Fire Light Strength": "Watt intensity multiplier for the automatic dynamic fire light.",
    "Enable Cache": "Stores simulated frames in RAM so timeline scrubbing and playback stay instant.",
    "Disk Cache": "Saves cached frames next to your .blend file so results reload without re-baking.",
    "Material": "Volumetric smoke and fire shader assigned to the output volume geometry.",
    "Fire Mult": "Multiplies fire emission brightness on the active pyro shader.",
    "Blackbody Blend": "Mixes physical Kelvin blackbody glow (0 = artistic palette, 1 = pure blackbody).",
    "Heat Tint": "Shifts flame warmth colder/crimson (-) or hotter white-gold (+).",
    "Pyro Detail Scale": "Scales fine procedural shader noise frequency across fire and smoke.",
    "Smoke Mult": "Multiplies overall smoke opacity and light absorption thickness.",
    "Smoke Tint": "RGB color multiplier tinting smoke albedo without changing shader nodes.",
    "Shadow Tint": "RGB absorption color inside thick smoke self-shadows.",
    "Anisotropy": "Light scattering direction (- backward halo, 0 even, + forward silver lining).",
    # Master Group / Native Blender FX inputs
    "Native Voxel Preview": "Shows a fast Blender Mesh-to-Density voxel preview alongside the simulation.",
    "Native Preview Voxel Size": "Voxel size (meters) for Native Voxel Preview; smaller is sharper and heavier.",
    "Enable Native Grid Polish": "Applies Blender OpenVDB Grid Mean smoothing and Grid Prune cleanup.",
    "Native Smooth Width": "Neighborhood voxel radius used by native OpenVDB Grid Mean smoothing.",
    "Native Smooth Iterations": "Number of OpenVDB smoothing passes (higher = smoother, softer edges).",
    "Native Prune Threshold": "Removes near-zero voxels below this value to slim down sparse OpenVDB grids.",
    "Keep Base Mesh": "Includes the original input Emitter mesh alongside the simulated volume output.",
    "Enable Sparks": "Enables glowing velocity-stretched ember sparks on solver fluid points.",
    "Sparks Density": "Controls how many fluid points spawn visible glowing spark streaks (0-100%).",
    "Spark Size": "Base radius (meters) of each glowing spark sphere before velocity stretching.",
    "Spark Streak": "Motion-stretch multiplier elongating sparks along their fluid velocity.",
    "Sparks Material": "Emissive glowing shader assigned to spark instances.",
    "Enable Ash": "Enables floating dark burnt cinders in cooler smoke outside hot flames.",
    "Ash Density": "Controls how many cool smoke points spawn floating ash flakes (0-100%).",
    "Ash Size": "Base edge size (meters) of each tumbling burnt ash flake.",
    "Ash Material": "Dark charred surface shader assigned to ash flake instances.",
    "Enable Shockwave": "Enables an expanding ground shockwave ring synced to playback frames.",
    "Shockwave Radius": "Maximum outer radius (meters) reached by each expanding shockwave cycle.",
    "Shockwave Speed": "Expansion speed multiplier controlling how fast the ring sweeps outward.",
    "Shockwave Center": "Local XYZ center point from which the shockwave ring expands.",
    "Shockwave Material": "Translucent glowing shader assigned to the shockwave ring.",
    "Flame Core Mesh": "Extracts an additive translucent mesh shell around hot flame contours.",
    "Flame Mesh Threshold": "Minimum Flame Grid density converted into the glowing Flame Core Shell mesh.",
    "Core Mesh Material": "Translucent ribbon glow shader assigned to the extracted flame core mesh.",
    "Output Scale": "Final XYZ scale applied to the combined simulation output geometry.",
    # Direct Native Sub-Group input socket names
    "Mesh": "Input mesh geometry voxelized into a Blender Density Grid.",
    "Enable Preview": "Turns the voxel emitter preview geometry on or off.",
    "Density": "Uniform density value written inside the voxelized mesh preview.",
    "Volume": "Input OpenVDB Volume geometry whose Density and Flame grids will be polished.",
    "Density Grid": "Named float Density Grid volume field passed in for smoothing and pruning.",
    "Flame Grid": "Named float Flame Grid volume field used for polish or core mesh extraction.",
    "Enable Native Polish": "Switches between raw solver volume and OpenVDB smoothed/pruned grids.",
    "Smooth Width": "Voxel neighborhood width for OpenVDB Grid Mean smoothing.",
    "Smooth Iterations": "Number of smoothing passes applied to Density and Flame grids.",
    "Prune Threshold": "Voxels below this value are pruned away to optimize sparse OpenVDB data.",
    "Points": "Input solver Sparks point cloud with pg_vel and pg_temp attributes.",
}


CONTEXT_INPUT_DESCRIPTIONS: Dict[Tuple[str, str], str] = {
    ("PyroSourceNode", "Pyro Modules"): "Optional upstream module chain; connects another module before Source.",
    ("PyroCombustionNode", "Pyro Modules"): "Connect Pyro Source or another upstream module here to combine settings.",
    ("PyroShapingNode", "Pyro Modules"): "Connect upstream Pyro modules here to combine shaping on top of them.",
    ("PyroForcesNode", "Pyro Modules"): "Connect upstream Pyro modules here to layer forces onto the chain.",
    ("PyroDomainNode", "Pyro Modules"): "Connect upstream Pyro modules here to add sparse grid and collider overrides.",
    ("PyroLookDevNode", "Pyro Modules"): "Connect upstream Pyro modules here before wiring into the Solver.",
    ("PyroLookDevNode", "Material"): "Base volume material modified or passed through to the Solver.",
    ("PyroSmokeFireSolverNode", "Pyro Modules"): "Connect chained Pyro modules here to override matching solver parameters.",
}


OUTPUT_SOCKET_DESCRIPTIONS: Dict[str, str] = {
    "Volume": "Simulated OpenVDB volume with density, flame, and Kelvin temperature grids.",
    "Geometry": "Combined simulation geometry (volume, active FX, and optional base mesh).",
    "Sparks": "Point cloud of fluid-advected embers with pg_vel velocity and pg_temp heat.",
    "Density Grid": "Smoke density float field for native OpenVDB Grid nodes or downstream FX.",
    "Flame Grid": "Active flame float field for native OpenVDB polish or Flame Core Shell extraction.",
    "Temperature Grid": "Kelvin temperature float field driven by combustion and cooling.",
    "Rest Grid": "Advected flow-rest vector field used to lock noise patterns onto moving smoke.",
    "Pyro Modules": "Updated Pyro module chain; wire into the next Pyro module or Solver input.",
    "Material": "Configured Pyro volume material ready to link directly into Solver Material.",
}


CONTEXT_OUTPUT_DESCRIPTIONS: Dict[Tuple[str, str], str] = {
    ("NATIVE_VOXEL_EMITTER", "Volume"): "Voxelized density preview volume generated from the input mesh.",
    ("NATIVE_VOLUME_POLISH", "Volume"): "Smoothed and pruned OpenVDB volume ready to view or join.",
    ("NATIVE_VOLUME_POLISH", "Density Grid"): "Smoothed and pruned float Density Grid after OpenVDB filtering.",
    ("NATIVE_VOLUME_POLISH", "Flame Grid"): "Smoothed and pruned float Flame Grid ready for rendering or mesh extraction.",
    ("NATIVE_SPARKS", "Geometry"): "Instanced glowing ember streak geometry aligned along solver spark velocity.",
    ("NATIVE_ASH", "Geometry"): "Instanced burnt ash flake geometry drifting in cooler smoke.",
    ("NATIVE_SHOCKWAVE", "Geometry"): "Animated expanding shockwave ring mesh sliding across the ground plane.",
    ("NATIVE_FLAME_CORE", "Geometry"): "Smooth translucent ribbon shell mesh extracted from the Flame Grid.",
    ("SMOKE_FIRE_SIM_GROUP", "Geometry"): "Combined fire/smoke volume plus enabled sparks, ash, shockwave, and core FX.",
    ("MODULAR_PYRO_PIPELINE", "Geometry"): "Combined modular Pyro volume plus enabled sparks, ash, shockwave, and core FX.",
}


_PREFIX_TO_KIND = {
    ".PG_SF_Internal_": "PyroSmokeFireSolverNode",
    ".PG_Mod_SRC_": "PyroSourceNode",
    ".PG_Mod_CMB_": "PyroCombustionNode",
    ".PG_Mod_SHP_": "PyroShapingNode",
    ".PG_Mod_FRC_": "PyroForcesNode",
    ".PG_Mod_DOM_": "PyroDomainNode",
    ".PG_Mod_LKD_": "PyroLookDevNode",
}

_EXACT_TREE_TO_KIND = {
    "PG Native Voxel Emitter": "NATIVE_VOXEL_EMITTER",
    "PG Native Volume Polish": "NATIVE_VOLUME_POLISH",
    "PG Native Sparks & Embers": "NATIVE_SPARKS",
    "PG Native Ash & Cinders": "NATIVE_ASH",
    "PG Native Shockwave Ring": "NATIVE_SHOCKWAVE",
    "PG Native Flame Core Shell": "NATIVE_FLAME_CORE",
    "Smoke & Fire Simulation": "SMOKE_FIRE_SIM_GROUP",
    "Smoke & Fire Modular Pipeline": "MODULAR_PYRO_PIPELINE",
}


def get_node_description(node_kind: str) -> str:
    """Return short node/operator description for any Pyro node kind or sub-group key."""
    return NODE_DESCRIPTIONS.get(node_kind, "")


def get_panel_description(panel_title: str) -> str:
    """Return short description for a collapsible node interface panel."""
    return PANEL_DESCRIPTIONS.get(panel_title, "")


def get_socket_description(name: str, in_out: str, node_kind: Optional[str] = None) -> str:
    """Return short tooltip description for an input or output socket."""
    if in_out == "OUTPUT":
        if node_kind and (node_kind, name) in CONTEXT_OUTPUT_DESCRIPTIONS:
            return CONTEXT_OUTPUT_DESCRIPTIONS[(node_kind, name)]
        return OUTPUT_SOCKET_DESCRIPTIONS.get(name, "")
    if node_kind and (node_kind, name) in CONTEXT_INPUT_DESCRIPTIONS:
        return CONTEXT_INPUT_DESCRIPTIONS[(node_kind, name)]
    return INPUT_SOCKET_DESCRIPTIONS.get(name, "")


def infer_node_kind_from_tree_name(tree_name: str) -> Optional[str]:
    """Map an addon NodeTree name (handling .001 duplicates) to its tooltip registry key."""
    if not tree_name:
        return None
    for prefix, kind in _PREFIX_TO_KIND.items():
        if tree_name.startswith(prefix):
            return kind
    base = _NUMERIC_SUFFIX_RE.sub("", tree_name)
    return _EXACT_TREE_TO_KIND.get(base)


def apply_tree_tooltips(nt: "bpy.types.NodeTree", node_kind: Optional[str] = None) -> None:
    """Populate description fields on a NodeTree and all of its interface panels and sockets."""
    if nt is None:
        return
    kind = node_kind or infer_node_kind_from_tree_name(getattr(nt, "name", ""))
    if kind:
        desc = get_node_description(kind)
        if desc and hasattr(nt, "description"):
            nt.description = desc
    iface = getattr(nt, "interface", None)
    if iface is None:
        return
    for item in iface.items_tree:
        if not hasattr(item, "description"):
            continue
        itype = getattr(item, "item_type", "SOCKET")
        if itype == "PANEL":
            pdesc = get_panel_description(item.name)
            if pdesc:
                item.description = pdesc
        elif itype == "SOCKET":
            sdesc = get_socket_description(item.name, getattr(item, "in_out", "INPUT"), kind)
            if sdesc:
                item.description = sdesc


def sync_node_instance_socket_tooltips(node: "bpy.types.Node", node_kind: Optional[str] = None) -> None:
    """Mirror interface socket descriptions onto live node.inputs and node.outputs sockets."""
    if node is None:
        return
    nt = getattr(node, "node_tree", None)
    kind = node_kind or (
        node.bl_idname if getattr(node, "bl_idname", "") in NODE_DESCRIPTIONS else None
    )
    if kind is None and nt is not None:
        kind = infer_node_kind_from_tree_name(getattr(nt, "name", ""))

    iface = getattr(nt, "interface", None) if nt is not None else None
    if iface is not None:
        in_by_id = {getattr(s, "identifier", ""): s for s in node.inputs}
        out_by_id = {getattr(s, "identifier", ""): s for s in node.outputs}
        for item in iface.items_tree:
            if getattr(item, "item_type", "SOCKET") != "SOCKET":
                continue
            in_out = getattr(item, "in_out", "INPUT")
            sdesc = get_socket_description(item.name, in_out, kind) or getattr(item, "description", "")
            if not sdesc:
                continue
            by_id = in_by_id if in_out == "INPUT" else out_by_id
            coll = node.inputs if in_out == "INPUT" else node.outputs
            live_sock = by_id.get(getattr(item, "identifier", "")) or coll.get(item.name)
            if live_sock is not None and hasattr(live_sock, "description"):
                live_sock.description = sdesc
        return

    # Fallback if tree has no accessible interface
    for coll, in_out in ((node.inputs, "INPUT"), (node.outputs, "OUTPUT")):
        for sock in coll:
            sdesc = get_socket_description(sock.name, in_out, kind)
            if sdesc and hasattr(sock, "description"):
                sock.description = sdesc


def sync_all_blend_tooltips() -> None:
    """Refresh tooltips on all existing Pyro / Native FX node groups and node instances in .blend."""
    if bpy is None or getattr(bpy, "data", None) is None:
        return
    synced_trees = set()
    for nt in bpy.data.node_groups:
        kind = infer_node_kind_from_tree_name(getattr(nt, "name", ""))
        if kind is not None:
            apply_tree_tooltips(nt, kind)
            synced_trees.add(nt.as_pointer())

    for nt in bpy.data.node_groups:
        if getattr(nt, "bl_idname", "") != "GeometryNodeTree":
            continue
        for node in nt.nodes:
            bl_id = getattr(node, "bl_idname", "")
            sub_nt = getattr(node, "node_tree", None)
            sub_kind = infer_node_kind_from_tree_name(getattr(sub_nt, "name", "")) if sub_nt is not None else None
            node_kind = bl_id if bl_id in NODE_DESCRIPTIONS else sub_kind
            if node_kind is None:
                continue
            if sub_nt is not None and sub_nt.as_pointer() not in synced_trees:
                apply_tree_tooltips(sub_nt, node_kind)
                synced_trees.add(sub_nt.as_pointer())
            sync_node_instance_socket_tooltips(node, node_kind=node_kind)

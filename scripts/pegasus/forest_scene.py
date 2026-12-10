import os
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "render"))

from scene import ground_lookup, split_scene, surround_ground, surround_items

TREES = {"birch": (("Gray_Birch/Gray_Birch.usd",), 0.020),
         "spruce": (("Norway_Spruce/Norway_Spruce.usd", "Douglas_Fir/Douglas_Fir.usd"), 0.035),
         "pine": (("Douglas_Fir/Douglas_Fir.usd",), 0.028)}
ROCK, BUSH, BLUEBERRY, GRASS = ("Rock_obj/Rock.usd", "Bush_obj/Bush.usd", "Blueberry_obj/Blueberry.usd",
                                "Grass_Short_B/Grass_Short_B.usd")
VEG_HEIGHT = {BUSH: 1.766, BLUEBERRY: 0.387, GRASS: 0.327}
BARK, LEAVES = (0.24, 0.15, 0.08), (0.10, 0.26, 0.08)
VEG_DENSITY, GRASS_DENSITY = 30.0, 20.0
CLUSTER_CHANCE, CLUSTER_SIZE, CLUSTER_RADIUS = 0.3, (5, 15), 0.15
VEG_XY, VEG_Z = (0.7, 1.1), (0.8, 1.0)
CLEARING = 3.0
RING = 12.0


def color_material(stage, path, color, roughness=0.85):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def visual_mesh(stage, path, verts, faces, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def ground_material(stage, path, root):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    for name, tex in (("diffuse_texture", "Albedo"), ("normalmap_texture", "Normal"),
                      ("ao_texture", "AmbientOcclusion"), ("reflectionroughness_texture", "Roughness")):
        shader.CreateInput(name, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"{root}/textures/Steinwurzel_{tex}.tif"))
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("ao_to_diffuse", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    return material


def world_size(stage, path):
    prim = stage.GetPrimAtPath(path)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
    return np.zeros(3) if box.IsEmpty() else np.array(box.GetSize())


class Library:
    def __init__(self, stage, root, names):
        self.stage, self.size, self.path = stage, {}, {}
        UsdGeom.Xform.Define(stage, "/World/Prototypes")
        for i, name in enumerate(dict.fromkeys(names)):
            if not root or not os.path.isfile(f"{root}/{name}"):
                continue
            path = f"/World/Prototypes/P{i}"
            UsdGeom.Xform.Define(stage, path)
            model = UsdGeom.Xform.Define(stage, f"{path}/Model").GetPrim()
            model.GetReferences().AddReference(f"{root}/{name}")
            for attr in model.GetAttributes():
                if "unitsResolve" in attr.GetName():
                    model.RemoveProperty(attr.GetName())
            UsdGeom.Xformable(model).ClearXformOpOrder()
            for prim in Usd.PrimRange(model):
                for schema in prim.GetAppliedSchemas():
                    if schema.startswith(("Physics", "Physx")):
                        prim.RemoveAppliedSchema(schema)
            size = world_size(stage, path)
            if size[2] > 1e-6:
                self.size[name], self.path[name] = size, path
            else:
                stage.RemovePrim(path)
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Prototypes")).MakeInvisible()

    def place(self, path, name, pos, yaw, scale):
        prim = self.stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddInternalReference(self.path[name])
        UsdGeom.Imageable(prim).MakeVisible()
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(x) for x in pos)))
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(np.cos(yaw / 2)), 0.0, 0.0,
                                                                         float(np.sin(yaw / 2))))
        xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(x) for x in scale)))


def add_trees(stage, lib, trees, spread):
    rng = np.random.default_rng(0)
    bark = color_material(stage, "/World/Looks/bark", BARK, 0.9)
    leaves = color_material(stage, "/World/Looks/leaves", LEAVES, 0.8)
    for i, (species, xy, base, h, r) in enumerate(trees):
        path, yaw = f"/World/Trees/Tree_{i}", rng.uniform(0, 2 * np.pi)
        name = next((m for m in TREES[species][0] if m in lib.size), None)
        if name:
            s = h / lib.size[name][2]
            k = spread * rng.uniform(0.9, 1.15)
            lib.place(path, name, (xy[0], xy[1], base), yaw, (s * k, s * k, s))
            continue
        trunk = UsdGeom.Cylinder.Define(stage, f"{path}_trunk")
        trunk.CreateRadiusAttr(float(r))
        trunk.CreateHeightAttr(float(h))
        trunk.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), float(base + h / 2)))
        UsdShade.MaterialBindingAPI.Apply(trunk.GetPrim()).Bind(bark)
        crown = UsdGeom.Cone.Define(stage, f"{path}_crown")
        crown.CreateRadiusAttr(float(spread * (1.0 + 2.0 * r)))
        crown.CreateHeightAttr(0.6 * float(h))
        crown.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), float(base + 0.68 * h)))
        UsdShade.MaterialBindingAPI.Apply(crown.GetPrim()).Bind(leaves)


def add_rocks(stage, lib, verts, rocks):
    if ROCK not in lib.size:
        if rocks:
            visual_mesh(stage, "/World/RockMesh", verts, np.concatenate([r[0] for r in rocks]),
                        color_material(stage, "/World/Looks/rock", (0.33, 0.32, 0.30), 0.95))
        return
    rng = np.random.default_rng(1)
    for i, (_, xy, z0, r) in enumerate(rocks):
        s = 2.0 * r / lib.size[ROCK][:2].max()
        lib.place(f"/World/Rocks/Rock_{i}", ROCK, (xy[0], xy[1], z0 + 0.3 * r), rng.uniform(0, 2 * np.pi), (s, s, s))


def free_spots(rng, n, lo, hi, blocked, gap):
    pts = rng.uniform(lo * 0.98, hi * 0.98, size=(n, 2))
    if len(blocked):
        d = np.sqrt(((pts[:, None, :] - blocked[None, :, :2]) ** 2).sum(-1)) - blocked[None, :, 2]
        pts = pts[d.min(axis=1) > gap]
    return pts


def add_vegetation(lib, height, half, trees, rocks, start_xy):
    rng = np.random.default_rng(2)
    edge = np.full(2, half + RING)
    area = float(np.prod(2 * edge))
    blocked = np.array([[t[1][0], t[1][1], t[4]] for t in trees] + [[r[1][0], r[1][1], r[3]] for r in rocks]
                       + [[start_xy[0], start_xy[1], CLEARING]]).reshape(-1, 3)

    def put(path, name, xy, dz=0.0):
        if name not in lib.size:
            return 0
        k = VEG_HEIGHT[name] / lib.size[name][2]
        sxy, sz = rng.uniform(*VEG_XY), rng.uniform(*VEG_Z)
        z = float(height(xy[None])[0]) + dz
        lib.place(path, name, (xy[0], xy[1], z), rng.uniform(0, 2 * np.pi), (k * sxy, k * sxy, k * sxy * sz))
        return 1

    placed = 0
    for i, c in enumerate(free_spots(rng, int(VEG_DENSITY * area / 100), -edge, edge, blocked, 0.4)):
        outside = (np.abs(c) > half).any()
        if outside and rng.random() > CLUSTER_CHANCE:
            placed += put(f"/World/Vegetation/Veg_{i}", BUSH, c)
        else:
            group = c + rng.normal(0, CLUSTER_RADIUS, size=(rng.integers(*CLUSTER_SIZE, endpoint=True), 2))
            placed += sum(put(f"/World/Vegetation/Veg_{i}_{j}", BLUEBERRY, xy) for j, xy in enumerate(group))
    for i, xy in enumerate(free_spots(rng, int(GRASS_DENSITY * area / 100), -edge, edge, blocked[: len(trees)], 0.2)):
        placed += put(f"/World/Grass/Grass_{i}", GRASS, xy, dz=-0.05)
    return placed


class FireLights:
    def __init__(self, stage, count):
        self.lights, self.ops = [], []
        for i in range(count):
            light = UsdLux.SphereLight.Define(stage, f"/World/FireLights/Light_{i}")
            light.CreateRadiusAttr(0.4)
            light.CreateColorAttr(Gf.Vec3f(1.0, 0.45, 0.12))
            light.CreateIntensityAttr(0.0)
            self.lights.append(light)
            self.ops.append(UsdGeom.Xformable(light).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble))

    def update(self, points, base, power):
        for i, (light, op) in enumerate(zip(self.lights, self.ops)):
            on = i < len(points)
            light.GetIntensityAttr().Set(float(60000.0 * power[i]) if on else 0.0)
            if on:
                op.Set(Gf.Vec3d(float(points[i][0]), float(points[i][1]), float(base[i]) + 1.2))


def build_forest(stage, verts, faces, root, half, start_xy, spread):
    ground, trees, rocks = split_scene(verts, faces)
    g_verts, g_faces = surround_ground(verts, ground, half, RING)
    mat = ground_material(stage, "/World/Looks/ground_pbr", root) if root else \
        color_material(stage, "/World/Looks/ground", (0.24, 0.2, 0.12), 0.95)
    visual_mesh(stage, "/World/Ground", g_verts, g_faces, mat)
    height = ground_lookup(g_verts, g_faces)
    lib = Library(stage, root, [m for models, _ in TREES.values() for m in models] + [ROCK, BUSH, BLUEBERRY, GRASS])
    all_trees, all_rocks = surround_items(trees, half, RING), surround_items(rocks, half, RING)
    add_trees(stage, lib, all_trees, spread)
    add_rocks(stage, lib, verts, all_rocks)
    placed = add_vegetation(lib, height, half, all_trees, all_rocks, start_xy) if lib.size else 0
    hdr = f"{root}/textures/autumn_park_2k.hdr" if root else ""
    sky = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Sky"))
    sky.CreateIntensityAttr(1000.0 if hdr and os.path.isfile(hdr) else 900.0)
    if hdr and os.path.isfile(hdr):
        sky.CreateTextureFileAttr(Sdf.AssetPath(hdr))
        sky.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    else:
        sky.CreateColorAttr(Gf.Vec3f(0.7, 0.8, 1.0))
    sun = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Sun"))
    sun.CreateIntensityAttr(1000.0)
    sun.CreateAngleAttr(1.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.93, 0.8))
    UsdGeom.Xformable(sun).AddOrientOp().Set(Gf.Quatf(0.91, 0.35, 0.2, 0.0))
    print(f"[SCENE] {len(trees)} trees, {len(rocks)} rocks in the tile, {len(all_trees)} with the ring, "
          f"{len(lib.size)} LARIAD models, {placed} plants, assets {root or 'missing'}", flush=True)
    return height

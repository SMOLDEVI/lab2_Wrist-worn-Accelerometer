"""
Blender 5.x script: creates a detailed 3D hair comb model (class: Comb_hair),
saves it to comb_model.blend, exports to comb_model.obj (+ .mtl) for OpenGL,
and renders a preview PNG if requested.

Run:
  blender --background --python create_comb_blender.py
"""
import math
import os
import bpy
import bmesh
from mathutils import Vector, Matrix


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name, rgba, roughness=0.25, metallic=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    # Also set viewport/diffuse color for MTL export compatibility
    mat.diffuse_color = rgba
    return mat


def add_bevel_and_smooth(obj, width=0.008, segments=2):
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(30.0)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)
    for poly in obj.data.polygons:
        poly.use_smooth = True


def create_box_mesh(name, size_xyz, loc_xyz, mat):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size_xyz), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()

    obj.location = Vector(loc_xyz)
    obj.data.materials.append(mat)
    return obj


def create_curved_spine_and_handle(mat_body, mat_accent, mat_gold):
    """
    Coordinate convention in Blender (Z-up):
      X: length of the comb (handle on -X, teeth section on +X)
      Y: thickness of the comb
      Z: height (spine on +Z, teeth pointing toward -Z)
    Origin (0, 0, 0) is near the grip transition (wrist/hand anchor).
    Total length: ~1.80 units (from x = -0.78 to x = +1.02).
    """
    parts = []

    # 1. Spine (back of the comb where teeth attach): x in [-0.06, +1.02]
    # Built as a smooth lofted profile along X for an ergonomic arch
    mesh_spine = bpy.data.meshes.new("Comb_Spine")
    obj_spine = bpy.data.objects.new("Comb_Spine", mesh_spine)
    bpy.context.collection.objects.link(obj_spine)

    bm = bmesh.new()
    n_seg = 28
    x_start, x_end = -0.06, 1.02
    rings = []

    for i in range(n_seg + 1):
        t = i / n_seg
        x = x_start + (x_end - x_start) * t
        # Gentle ergonomic arch on top, flat bottom at z = 0.0
        arch = 0.045 * math.sin(t * math.pi)
        top_z = 0.135 + arch - 0.03 * (t ** 2)
        bot_z = 0.0
        # Slight taper in thickness toward the tip
        half_y = 0.036 * (1.0 - 0.25 * (t ** 1.5))

        # 8-vertex rounded cross-section in YZ plane
        profile = [
            (x, -half_y * 0.72, bot_z),
            (x, -half_y, bot_z + 0.025),
            (x, -half_y, top_z - 0.030),
            (x, -half_y * 0.55, top_z),
            (x,  half_y * 0.55, top_z),
            (x,  half_y, top_z - 0.030),
            (x,  half_y, bot_z + 0.025),
            (x,  half_y * 0.72, bot_z),
        ]
        ring = [bm.verts.new(p) for p in profile]
        rings.append(ring)

    for i in range(n_seg):
        r1 = rings[i]
        r2 = rings[i + 1]
        m = len(r1)
        for j in range(m):
            jn = (j + 1) % m
            bm.faces.new((r1[j], r1[jn], r2[jn], r2[j]))

    # Cap ends
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_spine)
    bm.free()
    obj_spine.data.materials.append(mat_body)
    for p in obj_spine.data.polygons:
        p.use_smooth = True
    parts.append(obj_spine)

    # 2. Ergonomic Handle: x in [-0.78, -0.04]
    mesh_handle = bpy.data.meshes.new("Comb_Handle")
    obj_handle = bpy.data.objects.new("Comb_Handle", mesh_handle)
    bpy.context.collection.objects.link(obj_handle)

    bm = bmesh.new()
    n_h = 24
    xh_start, xh_end = -0.78, -0.04
    h_rings = []
    for i in range(n_h + 1):
        t = i / n_h  # 0 at butt of handle, 1 at collar near teeth
        x = xh_start + (xh_end - xh_start) * t
        # Ergonomic swell in middle of handle, rounded tip at t=0
        tip_scale = math.sin(min(1.0, t * 5.0) * math.pi * 0.5) if t < 0.2 else 1.0
        swell = 1.0 + 0.28 * math.sin(t * math.pi)
        half_z = (0.062 * swell) * (0.35 + 0.65 * tip_scale)
        half_y = (0.038 * swell) * (0.45 + 0.55 * tip_scale)
        center_z = 0.055 - 0.025 * (1.0 - t)

        # 12-vertex elliptical cross-section
        ring = []
        for k in range(12):
            ang = 2.0 * math.pi * k / 12.0
            vy = half_y * math.cos(ang)
            vz = center_z + half_z * math.sin(ang)
            ring.append(bm.verts.new((x, vy, vz)))
        h_rings.append(ring)

    for i in range(n_h):
        r1, r2 = h_rings[i], h_rings[i + 1]
        m = len(r1)
        for j in range(m):
            jn = (j + 1) % m
            bm.faces.new((r1[j], r1[jn], r2[jn], r2[j]))

    # Rounded end cap at butt of handle
    butt_center = bm.verts.new((xh_start - 0.025, 0.0, 0.030))
    for j in range(len(h_rings[0])):
        jn = (j + 1) % len(h_rings[0])
        bm.faces.new((h_rings[0][jn], h_rings[0][j], butt_center))
    bm.faces.new(h_rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_handle)
    bm.free()
    obj_handle.data.materials.append(mat_body)
    for p in obj_handle.data.polygons:
        p.use_smooth = True
    parts.append(obj_handle)

    # 3. Brass/Gold decorative collar ring at x = -0.05
    mesh_collar = bpy.data.meshes.new("Comb_Collar")
    obj_collar = bpy.data.objects.new("Comb_Collar", mesh_collar)
    bpy.context.collection.objects.link(obj_collar)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=0.062,
        radius2=0.068,
        depth=0.055,
    )
    # Rotate cylinder so its axis aligns with X, flatten slightly along Y
    bmesh.ops.rotate(
        bm,
        verts=bm.verts,
        cent=(0, 0, 0),
        matrix=Matrix.Rotation(math.radians(90.0), 3, "Y"),
    )
    bmesh.ops.scale(bm, vec=Vector((1.0, 0.66, 1.15)), verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector((-0.055, 0.0, 0.062)), verts=bm.verts)
    bm.to_mesh(mesh_collar)
    bm.free()
    obj_collar.data.materials.append(mat_gold)
    for p in obj_collar.data.polygons:
        p.use_smooth = True
    parts.append(obj_collar)

    # 4. Ivory/cream accent strip along the top ridge of the spine
    mesh_strip = bpy.data.meshes.new("Comb_AccentStrip")
    obj_strip = bpy.data.objects.new("Comb_AccentStrip", mesh_strip)
    bpy.context.collection.objects.link(obj_strip)
    bm = bmesh.new()
    s_rings = []
    for i in range(n_seg + 1):
        t = i / n_seg
        x = x_start + 0.04 + (x_end - x_start - 0.08) * t
        arch = 0.045 * math.sin(t * math.pi)
        top_z = 0.135 + arch - 0.03 * (t ** 2)
        hy = 0.015 * (1.0 - 0.2 * t)
        prof = [
            (x, -hy, top_z - 0.008),
            (x, -hy, top_z + 0.012),
            (x,  hy, top_z + 0.012),
            (x,  hy, top_z - 0.008),
        ]
        s_rings.append([bm.verts.new(p) for p in prof])
    for i in range(n_seg):
        r1, r2 = s_rings[i], s_rings[i + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new((r1[j], r1[jn], r2[jn], r2[j]))
    bm.faces.new(list(reversed(s_rings[0])))
    bm.faces.new(s_rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_strip)
    bm.free()
    obj_strip.data.materials.append(mat_accent)
    for p in obj_strip.data.polygons:
        p.use_smooth = True
    parts.append(obj_strip)

    return parts


def create_teeth(mat_teeth):
    """
    Create two sections of tapered, rounded teeth pointing down (-Z):
      - Coarse teeth: x in [0.02, 0.50] (13 teeth)
      - Fine teeth:   x in [0.55, 0.99] (19 teeth)
    """
    mesh = bpy.data.meshes.new("Comb_Teeth")
    obj = bpy.data.objects.new("Comb_Teeth", mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()

    def add_single_tooth(x_pos, width_x, thick_y, length_z):
        # Tapered rectangular/octagonal tooth with rounded tip
        z_levels = [
            (0.015, 1.00, 1.00),
            (-length_z * 0.45, 0.86, 0.85),
            (-length_z * 0.88, 0.62, 0.62),
            (-length_z * 0.97, 0.35, 0.35),
        ]
        rings = []
        for z, sx, sy in z_levels:
            hx = width_x * 0.5 * sx
            hy = thick_y * 0.5 * sy
            pts = [
                (x_pos - hx, -hy * 0.65, z),
                (x_pos - hx * 0.65, -hy, z),
                (x_pos + hx * 0.65, -hy, z),
                (x_pos + hx, -hy * 0.65, z),
                (x_pos + hx,  hy * 0.65, z),
                (x_pos + hx * 0.65,  hy, z),
                (x_pos - hx * 0.65,  hy, z),
                (x_pos - hx,  hy * 0.65, z),
            ]
            rings.append([bm.verts.new(p) for p in pts])

        for i in range(len(rings) - 1):
            r1, r2 = rings[i], rings[i + 1]
            m = len(r1)
            for j in range(m):
                jn = (j + 1) % m
                bm.faces.new((r1[j], r1[jn], r2[jn], r2[j]))

        # Cap top and rounded bottom tip
        bm.faces.new(rings[0])
        tip = bm.verts.new((x_pos, 0.0, -length_z))
        last = rings[-1]
        for j in range(len(last)):
            jn = (j + 1) % len(last)
            bm.faces.new((last[j], last[jn], tip))

    # Coarse teeth section
    n_coarse = 13
    for i in range(n_coarse):
        t = i / (n_coarse - 1)
        x = 0.02 + 0.47 * t
        length = 0.255 + 0.015 * math.sin(t * math.pi)
        add_single_tooth(x, width_x=0.016, thick_y=0.030, length_z=length)

    # Fine teeth section
    n_fine = 19
    for i in range(n_fine):
        t = i / (n_fine - 1)
        x = 0.54 + 0.45 * t
        # Slight rounding at the very end of the comb
        end_taper = 1.0 - 0.18 * (t ** 4)
        length = 0.255 * end_taper
        add_single_tooth(x, width_x=0.011, thick_y=0.026, length_z=length)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat_teeth)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def setup_camera_and_lighting():
    # Studio 3-point lighting for nice .blend and preview render
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.35, -2.35, 0.65))
    direction = Vector((0.10, 0.0, -0.02)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    def add_light(name, energy, loc, size=2.0, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        d = Vector((0.1, 0.0, 0.0)) - lobj.location
        lobj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    add_light("KeyLight", 180.0, (1.5, -2.2, 2.0), size=2.5, color=(1.0, 0.96, 0.90))
    add_light("FillLight", 70.0, (-1.8, -1.6, 1.2), size=3.0, color=(0.85, 0.92, 1.0))
    add_light("RimLight", 120.0, (0.2, 2.0, 1.5), size=2.0, color=(1.0, 0.98, 0.92))

    # Subtle world background
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.06, 0.07, 0.09, 1.0)
        bg.inputs["Strength"].default_value = 1.0


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.abspath(os.path.join(out_dir, "..", "models"))
    os.makedirs(models_dir, exist_ok=True)

    clear_scene()

    # Materials (tortoiseshell/amber body, ivory accent, brushed gold collar)
    mat_body = make_material("Comb_Amber", (0.42, 0.16, 0.07, 1.0), roughness=0.22, metallic=0.05)
    mat_teeth = make_material("Comb_Teeth_Amber", (0.52, 0.22, 0.09, 1.0), roughness=0.20, metallic=0.04)
    mat_accent = make_material("Comb_Ivory_Accent", (0.92, 0.87, 0.76, 1.0), roughness=0.28, metallic=0.0)
    mat_gold = make_material("Comb_Gold_Collar", (0.85, 0.68, 0.26, 1.0), roughness=0.22, metallic=0.88)

    parts = create_curved_spine_and_handle(mat_body, mat_accent, mat_gold)
    teeth_obj = create_teeth(mat_teeth)
    parts.append(teeth_obj)

    # Join all comb parts into one clean mesh object with material slots
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    comb_obj = bpy.context.view_layer.objects.active
    comb_obj.name = "HairComb_3D"

    # Setup studio lighting and camera for .blend file
    setup_camera_and_lighting()

    # Save .blend file
    blend_path = os.path.join(out_dir, "comb_model.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[Blender] Saved: {blend_path}")

    # Export ONLY the comb mesh to OBJ + MTL (Y-up, -Z forward for OpenGL)
    bpy.ops.object.select_all(action="DESELECT")
    comb_obj.select_set(True)
    bpy.context.view_layer.objects.active = comb_obj

    obj_path = os.path.join(models_dir, "comb_model.obj")
    bpy.ops.wm.obj_export(
        filepath=obj_path,
        export_selected_objects=True,
        export_materials=True,
        export_normals=True,
        export_triangulated_mesh=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        global_scale=1.0,
    )
    print(f"[Blender] Exported OBJ: {obj_path}")
    print(
        f"[Blender] Mesh stats: {len(comb_obj.data.vertices)} verts, "
        f"{len(comb_obj.data.polygons)} polys, "
        f"{len(comb_obj.data.materials)} materials"
    )

    # Render a quick studio preview image using EEVEE/Cycles fallback
    scene = bpy.context.scene
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 640
    scene.render.filepath = os.path.join(out_dir, "comb_blender_preview.png")
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.render.engine = "BLENDER_EEVEE"
        bpy.ops.render.render(write_still=True)
        print(f"[Blender] Rendered preview: {scene.render.filepath}")
    except Exception as exc:
        print(f"[Blender] EEVEE render skipped ({exc}), trying Cycles CPU...")
        try:
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.samples = 16
            bpy.ops.render.render(write_still=True)
            print(f"[Blender] Rendered Cycles preview: {scene.render.filepath}")
        except Exception as exc2:
            print(f"[Blender] Preview render skipped: {exc2}")


if __name__ == "__main__":
    main()

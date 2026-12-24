# Blender (`bpy`) Quick Facts
- Run a script in Blender's Scripting workspace with the **Run Script** play button or `Alt+P` (macOS: `Option+P`), not `F7`.
- Headless execution: `blender --background --python script.py --python-exit-code 1`.
- Primitives (`bpy.ops.mesh.primitive_uv_sphere_add`, `primitive_cylinder_add`, etc.) are **meshes**, not modifiers. There is **no** "UV Sphere modifier" or "Cylinder modifier".
- Real modifiers include `SUBSURF`, `BOOLEAN`, `DISPLACE`, `BEVEL`, `SOLIDIFY`, `ARRAY`, and `REMESH` via `obj.modifiers.new(name, type=...)`.
- For PBR materials in Blender 4.x+, enable `mat.use_nodes = True` and edit the `Principled BSDF` node (`Base Color`, `Roughness`, `Metallic`, `Coat Weight`, `Subsurface Weight`, `Normal`).
- When asked for a Blender script, output a **complete, runnable Python script** first (start with `import bpy`) and keep prose brief.

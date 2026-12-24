# Blender (`bpy`) Quick Facts
- Run a script in Blender's Scripting workspace with the **Run Script** play button or `Alt+P` (macOS: `Option+P`), never `F7` or `Cmd+I`.
- Use `/blender` in Axiom chat. The headless command is `blender --background --python-exit-code 1 --python script.py`.
- Primitives (`bpy.ops.mesh.primitive_uv_sphere_add`, `primitive_cylinder_add`) are **meshes**, not modifiers. There is **no** "UV Sphere modifier" or "Cylinder modifier".
- Real modifiers use `mod = obj.modifiers.new(name, type='DISPLACE')`, with `mod.direction = 'NORMAL'` and `mod.strength = 0.02` (NOT `displacement_method` or `displacement_strength`).
- Attach a material to a new mesh with `obj.data.materials.append(mat)` (NOT `obj.material_slots[0].material = mat`, which raises `IndexError` when no slot exists).
- For PBR materials in Blender 4.x+, enable `mat.use_nodes = True` and use `bsdf = mat.node_tree.nodes.get("Principled BSDF") or mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")` (NOT `'PrincipledBSDF'`, and there is NO `'Subsurface'` node — set `bsdf.inputs['Subsurface Weight'].default_value`).
- Note: a **cricket ball** is glossy stitched **leather** (red or white), not felt (felt is a tennis ball).
- For an Axiom preview, import `os`, set `scene.render.filepath = os.environ["AXIOM_PREVIEW_PATH"]` and call `bpy.ops.render.render(write_still=True)`. Use the returned preview path for image inspection.
- Output a **complete, runnable Python script** first (start with `import bpy`) with minimal one-line comments.

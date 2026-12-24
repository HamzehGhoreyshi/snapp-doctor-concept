"""Renders how much each point of the heart turns away from the viewer (0 = faces you, 1 = edge).

blender -b --factory-startup -P heart_render.py -- heart.npz head.npz out_prefix first last
Writes 16-bit float EXRs: R = facing value, A = coverage. Colour is added later, in comp.py.
"""
import os
import sys
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timing as T

src, head, out, first, last = sys.argv[sys.argv.index('--') + 1 :][:5]
centres, first, last = np.load(head)['centres'], int(first), int(last)  # picture x of the heart per frame
unit = T.SIZE / 4.1

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
data = np.load(src)
verts, quads = data['verts'], data['quads']
mesh = bpy.data.meshes.new('heart')
mesh.vertices.add(len(verts))
mesh.vertices.foreach_set('co', verts.ravel())
mesh.loops.add(quads.size)
mesh.loops.foreach_set('vertex_index', quads.ravel())
mesh.polygons.add(len(quads))
mesh.polygons.foreach_set('loop_start', np.arange(0, quads.size, 4, dtype=np.int32))
mesh.update(calc_edges=True)
mesh.polygons.foreach_set('use_smooth', np.ones(len(quads), bool))
heart = bpy.data.objects.new('heart', mesh)
scene.collection.objects.link(heart)

mat = bpy.data.materials.new('facing')
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
weight, glow, end = (nt.nodes.new(t) for t in ('ShaderNodeLayerWeight', 'ShaderNodeEmission', 'ShaderNodeOutputMaterial'))
weight.inputs['Blend'].default_value = 0.5
nt.links.new(weight.outputs['Facing'], glow.inputs['Color'])
nt.links.new(glow.outputs[0], end.inputs['Surface'])
mesh.materials.append(mat)

cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
scene.collection.objects.link(cam)
cam.location, cam.rotation_euler = (0, -16, 0.40), (np.pi / 2, 0, 0)
cam.data.angle = 2 * np.arctan(2.05 / 16)  # a long lens, like the clip: the picture is 4.1 units wide and tall
scene.camera = cam

scene.render.engine = 'CYCLES'
scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = 12, False, 0
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = T.SIZE
scene.view_settings.view_transform = 'Raw'
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.render.image_settings.color_depth = '16'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.use_persistent_data = True

for n in range(first, last + 1):
    s = T.scale(n)
    heart.rotation_euler = (0, 0, np.radians(T.angle(n)))
    heart.scale = (s,) * 3
    heart.location = ((centres[n - T.FIRST] - 980) / unit, 0, 0.40 * (1 - s))  # grows and beats around its middle
    scene.render.filepath = f'{out}{n:03d}.exr'
    bpy.ops.render.render(write_still=True)

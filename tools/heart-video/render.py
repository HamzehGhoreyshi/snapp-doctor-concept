"""Renders the turning chest and the heart inside it, as data: which way each point faces, not its colour.

blender -b --factory-startup -P render.py -- work_dir part parts
Reads body.npz and heart.npz. Several copies can run at once, each doing its own part of the frames.
b_NNN.exr: R, G = facing sideways and up (0.5 = straight at you), B = distance, A = coverage. h_NNN.exr: R = edge value, A = coverage.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as T

WORK, part, parts = sys.argv[sys.argv.index('--') + 1 :]
frames = [n for n in range(240) if T.move(n) > 0][int(part) :: int(parts)]
FAR = 30  # camera distance; without perspective it changes nothing
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene


def add(name, path):
    d = np.load(path)
    v, q = d['verts'], d['quads']
    m = bpy.data.meshes.new(name)
    m.vertices.add(len(v)); m.vertices.foreach_set('co', v.ravel())
    m.loops.add(q.size); m.loops.foreach_set('vertex_index', q.ravel())
    m.polygons.add(len(q)); m.polygons.foreach_set('loop_start', np.arange(0, q.size, 4, dtype=np.int32))
    m.update(calc_edges=True)
    m.polygons.foreach_set('use_smooth', np.ones(len(q), bool))
    o = bpy.data.objects.new(name, m)
    scn.collection.objects.link(o)
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    m.materials.append(mat); mat.node_tree.nodes.clear()
    return o, mat.node_tree


def link(nt, a, b):
    nt.links.new(a, b)


body, nt = add('body', f'{WORK}/body.npz')
geo, view, n, eye, rgb, glow, end = (nt.nodes.new(t) for t in ('ShaderNodeNewGeometry', 'ShaderNodeVectorTransform', 'ShaderNodeSeparateXYZ', 'ShaderNodeCameraData', 'ShaderNodeCombineColor', 'ShaderNodeEmission', 'ShaderNodeOutputMaterial'))
view.vector_type, view.convert_from, view.convert_to = 'NORMAL', 'WORLD', 'CAMERA'
link(nt, geo.outputs['Normal'], view.inputs['Vector']); link(nt, view.outputs['Vector'], n.inputs[0])
for src, mul, plus, dst in ((n.outputs['X'], 0.5, 0.5, 'Red'), (n.outputs['Y'], 0.5, 0.5, 'Green'), (eye.outputs['View Z Depth'], 1 / 16, 0.5 - FAR / 16, 'Blue')):
    m = nt.nodes.new('ShaderNodeMath'); m.operation = 'MULTIPLY_ADD'
    m.inputs[1].default_value, m.inputs[2].default_value = mul, plus
    link(nt, src, m.inputs[0]); link(nt, m.outputs[0], rgb.inputs[dst])
link(nt, rgb.outputs[0], glow.inputs['Color']); link(nt, glow.outputs[0], end.inputs['Surface'])

heart, nt = add('heart', f'{WORK}/heart.npz')
weight, glow, end = (nt.nodes.new(t) for t in ('ShaderNodeLayerWeight', 'ShaderNodeEmission', 'ShaderNodeOutputMaterial'))
weight.inputs['Blend'].default_value = 0.5
link(nt, weight.outputs['Facing'], glow.inputs['Color']); link(nt, glow.outputs[0], end.inputs['Surface'])

cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
scn.collection.objects.link(cam); scn.camera = cam
cam.data.type = 'ORTHO'
cam.rotation_euler = (np.pi / 2, 0, 0)
cam.data.clip_end = 100
scn.render.engine = 'CYCLES'
scn.cycles.samples, scn.cycles.use_denoising, scn.cycles.max_bounces = 16, False, 0
scn.render.film_transparent = True
scn.view_settings.view_transform = 'Raw'
s = scn.render.image_settings
s.file_format, s.color_depth, s.color_mode = 'OPEN_EXR', '16', 'RGBA'
scn.render.use_persistent_data = True


def shoot(box, a, path, zoom=1.0, about=(0, 0)):
    """box = x0, x1, y0, y1 in clip pixels. The camera goes around the still model: far quicker than turning the model."""
    w, h = box[1] - box[0], box[3] - box[2]
    scn.render.resolution_x, scn.render.resolution_y = w, h
    cam.data.ortho_scale = max(w, h) / 100 / zoom
    x, z = (box[0] + box[1]) / 200 - T.AXIS / 100, 10.8 - (box[2] + box[3]) / 200
    x, z = about[0] + (x - about[0]) / zoom, about[1] + (z - about[1]) / zoom
    cam.location = (x * np.cos(a) - FAR * np.sin(a), -x * np.sin(a) - FAR * np.cos(a), z)
    cam.rotation_euler = (np.pi / 2, 0, -a)
    scn.render.filepath = path
    bpy.ops.render.render(write_still=True)


heart.hide_render = True
for f in frames:
    shoot(T.BODY_BOX, np.radians(T.angle(f)), f'{WORK}/b_{f:03d}.exr')
body.hide_render, heart.hide_render = True, False
x, y, z = T.HEART
heart.scale, heart.location = (T.SIZE,) * 3, (x, y, z - 0.40 * T.SIZE)
for f in frames:
    a = np.radians(T.angle(f))
    shoot(T.HEART_BOX, a, f'{WORK}/h_{f:03d}.exr', 1 + 0.045 * T.beat(f), (x * np.cos(a) - y * np.sin(a), z))

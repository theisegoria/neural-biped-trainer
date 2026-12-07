# Exports the realistic male and female bodies of Blender Studio's Human Base Meshes bundle as skinned body assets.
# Usage: Blender -b --disable-autoexec --factory-startup <bundle.blend> --python Scripts/export-bodies.py -- <output folder>
# Writes male.nbsbody and female.nbsbody (layout: StageBodyAsset in Sources/NeuralBipedStudio/Viewport/StageBodyMesh.swift)
# and prints a JSON report per body. See Resources/Bodies/PROVENANCE.md.
import bpy, sys, struct, json
import numpy as np
from mathutils import Vector

out_dir = sys.argv[sys.argv.index('--') + 1]
LEVEL = 1
BONES = ['pelvis', 'abdomen', 'chest', 'head',
         'upper_arm.L', 'forearm.L', 'hand.L', 'upper_arm.R', 'forearm.R', 'hand.R',
         'thigh.L', 'shank.L', 'foot.L', 'toes.L', 'thigh.R', 'shank.R', 'foot.R', 'toes.R']
# Face-set ids of the body's regions (the same in both bodies; checked below by position).
TORSO, HEAD, PELVIS, ABDOMEN = 1, 17, 18, 19
PAIRS = {'upper_arm': (20, 21), 'forearm': (11, 12), 'hand': (9, 10), 'thigh': (23, 24), 'shank': (15, 16),
         'foot': (13, 14), 'toes': (25, 26)}

def coords(mesh):
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64); mesh.vertices.foreach_get('co', co)
    return co.reshape(-1, 3)

def export(name, out_name):
    body = bpy.data.objects[name]
    eyes = [bpy.data.objects[name + '.eye.L'], bpy.data.objects[name + '.eye.R']]
    scene = bpy.context.scene
    if body.name not in scene.collection.all_objects: scene.collection.objects.link(body)
    origin = body.location.copy()
    body.location = (0, 0, 0)
    mesh = body.data
    co = coords(mesh)
    floor = co[:, 2].min()
    fs = np.empty(len(mesh.polygons), dtype=np.int32); mesh.attributes['.sculpt_face_set'].data.foreach_get('value', fs)
    sets = [set() for _ in mesh.vertices]
    for p, v in zip(mesh.polygons, fs):
        for i in p.vertices: sets[i].add(int(v))
    def region(a): return np.array([i for i, s in enumerate(sets) if a in s])
    def seam(a, b):
        idx = [i for i, s in enumerate(sets) if a in s and b in s]
        assert len(idx) > 6, (name, a, b, len(idx))
        return co[idx].mean(0)
    side = {}
    for key, (a, b) in PAIRS.items():
        xa, xb = co[region(a)][:, 0].mean(), co[region(b)][:, 0].mean()
        assert xa * xb < 0, (key, xa, xb)
        side[key] = {'L': a if xa > 0 else b, 'R': b if xa > 0 else a}   # the figure faces -y, so its left is +x
    height = co[:, 2].max() - floor
    J = {}
    for s in 'LR':
        sign = 1 if s == 'L' else -1
        groin = seam(side['thigh'][s], PELVIS)
        # The thigh region starts at the fold under the buttock; the hip joint is higher, at about 0.525 of stature.
        J['hip.' + s] = np.array([groin[0], groin[1], floor + 0.525 * height])
        J['knee.' + s] = seam(side['thigh'][s], side['shank'][s])
        J['ankle.' + s] = seam(side['shank'][s], side['foot'][s])
        J['ball.' + s] = seam(side['foot'][s], side['toes'][s])
        toes = co[region(side['toes'][s])]
        d = J['ball.' + s] - J['ankle.' + s]; d[2] = 0; d /= np.linalg.norm(d)
        J['toe_tip.' + s] = J['ball.' + s] + d * ((toes - J['ball.' + s]) @ d).max()
        # The arm's face set meets the torso at the armpit; the shoulder joint is higher, at about 0.818 of stature.
        armpit = seam(side['upper_arm'][s], TORSO)
        J['shoulder.' + s] = np.array([armpit[0], armpit[1], floor + 0.818 * height])
        J['elbow.' + s] = seam(side['upper_arm'][s], side['forearm'][s])
        J['wrist.' + s] = seam(side['forearm'][s], side['hand'][s])
        hand = co[region(side['hand'][s])]
        d = J['wrist.' + s] - J['elbow.' + s]; d /= np.linalg.norm(d)
        J['hand_tip.' + s] = J['wrist.' + s] + d * ((hand - J['wrist.' + s]) @ d).max()
    J['hips'] = (J['hip.L'] + J['hip.R']) / 2
    J['lumbar'] = seam(PELVIS, ABDOMEN)
    J['thoracic'] = seam(ABDOMEN, TORSO)
    J['neck'] = seam(TORSO, HEAD)
    J['head_top'] = np.array([J['neck'][0], J['neck'][1], co[:, 2].max()])
    for k in ('hips', 'lumbar', 'thoracic', 'neck', 'head_top'): J[k][0] = 0
    segments = {'pelvis': ('hips', 'lumbar'), 'abdomen': ('lumbar', 'thoracic'), 'chest': ('thoracic', 'neck'), 'head': ('neck', 'head_top')}
    for s in 'LR':
        segments.update({'upper_arm.' + s: ('shoulder.' + s, 'elbow.' + s), 'forearm.' + s: ('elbow.' + s, 'wrist.' + s),
                         'hand.' + s: ('wrist.' + s, 'hand_tip.' + s), 'thigh.' + s: ('hip.' + s, 'knee.' + s),
                         'shank.' + s: ('knee.' + s, 'ankle.' + s), 'foot.' + s: ('ankle.' + s, 'ball.' + s),
                         'toes.' + s: ('ball.' + s, 'toe_tip.' + s)})
    # A rig for Blender's automatic (bone heat) weights.
    arm = bpy.data.armatures.new(out_name + '_rig'); rig = bpy.data.objects.new(out_name + '_rig', arm)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for b in BONES:
        eb = arm.edit_bones.new(b); eb.head = Vector(J[segments[b][0]]); eb.tail = Vector(J[segments[b][1]])
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in bpy.context.view_layer.objects: o.select_set(False)
    body.hide_set(False); body.hide_viewport = False
    body.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    groups = {g.index: BONES.index(g.name) for g in body.vertex_groups if g.name in BONES}
    assert len(groups) == len(BONES), [g.name for g in body.vertex_groups]
    for md in body.modifiers:
        if md.type == 'MULTIRES': md.levels = LEVEL
        elif md.type == 'ARMATURE': md.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    ev = body.evaluated_get(dg); em = ev.to_mesh()
    pos = coords(em)
    n = len(pos)
    W = np.zeros((n, len(BONES)))
    for v in em.vertices:
        for g in v.groups:
            if g.group in groups: W[v.index, groups[g.group]] = g.weight
    unweighted = int((W.sum(1) < 1e-6).sum())
    tris = []
    for p in em.polygons:
        vs = list(p.vertices)
        for k in range(1, len(vs) - 1): tris.append((vs[0], vs[k], vs[k + 1]))
    ev.to_mesh_clear()
    head = BONES.index('head')
    for eye in eyes:
        m = eye.data; base = len(pos)
        bpy.context.view_layer.update()
        mw = body.matrix_world.inverted() @ eye.matrix_world
        ec = coords(m); ec = (np.array(mw.to_3x3()) @ ec.T).T + np.array(mw.translation)
        pos = np.vstack([pos, ec])
        w = np.zeros((len(ec), len(BONES))); w[:, head] = 1; W = np.vstack([W, w])
        flip = mw.to_3x3().determinant() < 0
        for p in m.polygons:
            vs = [base + i for i in p.vertices]
            if flip: vs.reverse()
            for k in range(1, len(vs) - 1): tris.append((vs[0], vs[k], vs[k + 1]))
    n = len(pos)
    assert n < 65536
    # Keep the three largest influences of each vertex, as bytes that sum to 255.
    order = np.argsort(-W, axis=1)[:, :3]
    top = np.take_along_axis(W, order, axis=1)
    top[top.sum(1) < 1e-6, 0] = 1
    top /= top.sum(1, keepdims=True)
    q = np.floor(top * 255 + 0.5).astype(np.int32)
    q[:, 0] += 255 - q.sum(1)
    assert (q >= 0).all() and (q.sum(1) == 255).all()
    # Blender axes (x left, y back, z up) to stage axes (x forward, y up, z right).
    def stage(p):
        p = np.asarray(p, dtype=np.float64)
        return np.stack([-p[..., 1], p[..., 2] - floor, -p[..., 0]], axis=-1)
    with open(f'{out_dir}/{out_name}.nbsbody', 'wb') as f:
        f.write(b'NBSBODY1'); f.write(struct.pack('<4I', n, len(tris), len(BONES), 0))
        for b in BONES:
            f.write(stage(J[segments[b][0]]).astype('<f4').tobytes()); f.write(stage(J[segments[b][1]]).astype('<f4').tobytes())
        f.write(stage(pos).astype('<f4').tobytes())
        f.write(np.hstack([order, np.zeros((n, 1))]).astype(np.uint8).tobytes())
        f.write(np.hstack([q, np.zeros((n, 1))]).astype(np.uint8).tobytes())
        f.write(np.array(tris).astype('<u2').tobytes())
    report = {'name': out_name, 'vertices': n, 'triangles': len(tris), 'height': float(height), 'unweighted': unweighted,
              'facesets': sorted(int(v) for v in np.unique(fs)),
              'joints': {k: [round(float(x), 4) for x in stage(v)] for k, v in J.items()}}
    print('REPORT', json.dumps(report))

export('GEO-body_male_realistic', 'male')
export('GEO-body_female_realistic', 'female')

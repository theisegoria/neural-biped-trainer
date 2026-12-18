#!/usr/bin/env python3
"""Cook the articulated studio mannequin. Standard library only, no runtime dependency.

Coordinates in millimetres, +X forward, +Y up. Joint endpoints come from the
bundled CC0 rig. All exterior geometry is constructed here, independently of
the human mesh. Each closed part is attached to exactly one link.
"""
from collections import Counter
from hashlib import sha256
from math import cos, sin, pi, copysign, sqrt
from pathlib import Path
from struct import pack, unpack_from
import argparse

ROOT = Path(__file__).resolve().parents[1] / "Resources" / "Bodies"
SOURCE = "0dee9da7075d679a6db3b6eb34a8220e9d4ef54a405fbd26f3d43ec1ef9b8840"
raw = (ROOT / "male.nbsbody").read_bytes()
if sha256(raw).hexdigest() != SOURCE:
    raise ValueError("Review the joint positions before changing the source rig.")
rig = raw[24:24+18*24]
heads = [tuple(1000*x for x in unpack_from("<3f", rig, i*24)) for i in range(18)]
tails = [tuple(1000*x for x in unpack_from("<3f", rig, i*24+12)) for i in range(18)]
shell, core, steel, glass, amber, blue, trim = range(7)
points, triangles, links, finishes = [], [], [], []
X, Y, Z = (1,0,0), (0,1,0), (0,0,1)


def add(*vs):
    return tuple(map(sum, zip(*vs)))


def scale(v, a):
    return tuple(x*a for x in v)


def delta(v, w):
    return add(v, scale(w, -1))


def length(v):
    return sqrt(sum(x*x for x in v))


def unit(v):
    return scale(v, 1/length(v))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def point(v, bone, surface, brightness):
    points.append(scale(v, 0.001))
    links.append(bone)
    finishes.append((surface, round(255*brightness)))
    return len(points)-1


def loft(bone, surface, origin, axis, front, rings, n=24, power=1, curve=None):
    """Closed superellipse sections. Rows are distance, radii, forward offset and shading."""
    axis = unit(axis)
    side = unit(cross(axis, front))
    front = cross(side, axis)
    start = len(points)
    centers = []
    for row in rings:
        t, rx, rz = row[:3]
        center = add(origin, scale(axis, t), scale(front, row[3] if len(row)>3 else 0))
        brightness = row[4] if len(row)>4 else 1.0
        centers.append((center, brightness))
        for j in range(n):
            angle = 2*pi*j/n
            a, b = (copysign(abs(x)**power, x) for x in (cos(angle),sin(angle)))
            p = add(center, scale(front, a*rx), scale(side, b*rz))
            if curve:
                p = add(p, scale(axis, curve(a, b, t)))
            point(p, bone, surface, brightness)
    for k in range(len(rings)-1):
        for j in range(n):
            a = start + k*n + j
            b = start + k*n + (j+1)%n
            triangles.extend(((a,b,b+n), (a,b+n,a+n)))
    for last in (False, True):
        offset = (len(rings)-1)*last
        c, brightness = centers[offset]
        pole = point(c, bone, surface, brightness)
        for j in range(n):
            a = start + offset*n + j
            b = start + offset*n + (j+1)%n
            triangles.append((pole,a,b) if last else (pole,b,a))


def ball(bone, surface, center, radii, n=20):
    x,y,z = radii
    angles = [pi*j/14 for j in range(-6,7)]
    loft(bone, surface, center, Y, X, [(y*sin(a), x*cos(a), z*cos(a), 0, 0.86+0.14*cos(a)) for a in angles], n)


def cuff(bone, surface, pos, axis, t, radius, width, aspect=1, front=X, n=24):
    lip = min(width*0.24,radius*0.1)
    rows = [(t+d, radius-e, (radius-e)*aspect, 0, ao) for d,e,ao in [
        (0,lip,0.78), (lip,0,1), (width-lip,0,1), (width,lip,0.85)]]
    loft(bone, surface, pos, axis, front, rows, n)


def disc(bone, pos, outward, radius, accent):
    """Recessed pivot with contrasting rim, hub and witness mark."""
    cuff(bone, steel, pos, outward, -radius*.24, radius, radius*.32, n=28)
    cuff(bone, core, pos, outward, radius*.07, radius*.84, radius*.07, n=28)
    cuff(bone, accent, pos, outward, radius*.13, radius*.59, radius*.05, n=28)
    cuff(bone, glass, pos, outward, radius*.17, radius*.45, radius*.06, n=28)


def torso():
    o = (0,0,0)
    # The soft, dark lumbar assembly is visible between articulated shell plates.
    loft(0, core, o,Y,X, [(836,51,56,17),(872,74,130,14),(920,89,125,11),(966,76,88,14)], 32)
    loft(0, shell, o,Y,X, [(846,63,55,18,.67),(856,75,83,16),(904,95,129,12),
         (935,96,130,12),(954,88,118,11),(958,84,112,11,.8)], 40,.83,
         lambda a,b,t: (abs(b)**2*41-12*max(0,a)) * max(0,(956-t)/110))
    loft(1, core, o,Y,X, [(919,63,86,12),(976,81,101,12),(1090,83,98,20),(1160,72,97,16)], 32,.89)
    for i in range(4):
        y = 975+i*34
        r = [87,84,86,90][i]
        loft(1, steel if i==0 else trim, o,Y,X, [(y,r-5,99,16,.58),(y+4,r,108,16),
            (y+20,r+1,109,16),(y+24,r-3,103,16,.8)], 32,.84,lambda a,b,t: -10*max(a,0))
    loft(2, core, o,Y,X, [(1075,77,96,20),(1170,95,120,21),(1320,90,150,9),(1400,69,123,2),(1438,51,60,0)], 36)
    # Tapered ribcage, raised breast plate and recessed collar.
    loft(2, shell, o,Y,X, [(1101,81,92,21,.62),(1109,89,110,20),(1178,106,135,18),
         (1251,118,153,13),(1312,119,158,8),(1355,106,145,4),(1380,84,131,1),
         (1418,62,79,0),(1421,55,61,0,.72)], 48,.87,
         lambda a,b,t: 24*b*b*max(0,(1280-t)/180) - 12*a*max(0,(t-1290)/130))
    loft(2, trim, (0,0,0),Y,X,[(1408,63,72,0),(1427,61,66,0),(1432,55,58,0)],32)
    # Direction badge on the sternum.
    cuff(2, core, (128,1285,0), X, -3, 23, 10, .68, Y)
    for j in range(3):
        cuff(2, amber, (137,1275+j*10,0), X, 0, 2.7, 2.4, 3.1, Y, 12)
    # Flex neck, ceramic cap and smoked wraparound optical band.
    loft(3, core, o,Y,X,[(1380,43,42,0),(1431,46,48,3),(1509,43,43,12),(1521,39,40,14)],28)
    for y in [1439,1452,1465]:
        cuff(3, trim, (5,y,0),Y,0,47,8,1.04)
    loft(3, shell, o,Y,X,[(1471,38,37,40,.63),(1476,58,48,35),(1503,79,67,24),
         (1553,94,77,16),(1609,98,80,12),(1640,90,74,10),(1665,74,63,9),
         (1680,50,44,9),(1688,27,24,9),(1690,6,6,9)],48,.93)
    def visor(a,b,t):
        return 12*(1-a)-5*max(a,0)**6
    loft(3, glass, o,Y,X,[(1548,85,69,19),(1551,95,78,20),(1563,98,80,19),
         (1598,99,81,16),(1604,95,79,15),(1607,90,76,15)],48,.89,visor)
    loft(3, blue, o,Y,X,[(1586,99,80,16),(1587,100,81,16),(1590,100,81,16),(1591,99,80,16)],48,.89,visor)
    for sign in (-1,1):
        disc(3, (7,1574,sign*79), scale(Z,sign), 28, steel)


def limbs(sign):
    arm, leg, tag = (4,10,amber) if sign < 0 else (7,14,blue)
    for bone in (arm,arm+1,leg,leg+1):
        o = heads[bone]
        d = delta(tails[bone], o)
        axis = unit(d)
        side = scale(unit(cross(axis, X)),sign)
        r1,r2 = {arm:(62,42), arm+1:(45,27),leg:(77,56),leg+1:(55,34)}[bone]
        # Leave a flex gap at each end. Inner bearings overlap both adjoining cuffs.
        length_mm = length(d)
        ball(bone, core, o, (r1*.93,r1*.96,r1*.92))
        cuff(bone, trim, o, axis, 0, r1*.77, length_mm*.32, .95)
        cuff(bone, core, o, axis, length_mm*.66, r2*.83, length_mm*.36)
        offset = -.35 if bone==arm else (.06 if bone==leg else .105)
        rows = [(offset,.72,0,.65),(offset+.038,.91,0,1),(.20,1,.02,1),(.34,1,.025,1),
                (.56,.86,.055,1),(.78,.83,.09,1),(.87,.92,.09,1),(.89,.85,.09,.72)]
        if bone==arm:
            rows = [(-.20,.35,0,.83),(-.16,.68,0,1),(-.09,.9,0,1),(.035,1.08,0,1),(.165,1.07,0,1),
                    (.315,.87,0,1),(.70,.75,.03,1),(.86,.90,.06,1),(.88,.85,.07,.73)]
        if bone==leg+1:
            rows=[(.075,.82,.04,.68),(.10,1,.04,1),(.24,1.11,-.06,1),(.36,1.17,-.11,1),
                  (.55,1.02,-.07,1),(.77,.94,0,1),(.895,.98,.02,1),(.91,.91,.02,.69)]
        section = []
        for t, factor, shift, ao in rows:
            r = (r1*(1-t)+r2*t)*factor
            section.append((length_mm*t,r,r*.94,shift*r1,ao))
        loft(bone, shell, o,axis,X,section,32,.89)
        # ID bands sit over the outer shell. Bearings stay rigid in deep flexion.
        t, r = (.83, r2*1.055) if bone==leg+1 else (.845, r2*1.02)
        if bone == arm:
            t, r = .225, 61
        cuff(bone, tag, o,axis,t*length_mm,r,8,.96)
        if bone in (leg+1,arm+1):
            disc(bone,add(o,scale(side,r1*.89)),side,r1*.68,tag)
        if bone==arm:
            disc(bone,add(o,scale(side,63)),side,27,steel)
        if bone==leg:
            disc(bone,add(o,scale(side,69)),side,36,steel)
    # Rounded finger links and an opposing thumb on a dark technical glove.
    hand = arm+2
    o = heads[hand]
    axis = unit(delta(tails[hand],o))
    side = scale(unit(cross(axis,X)),sign)
    finger_axis = unit(add(axis,scale(side,-.18)))
    loft(hand, core, o,axis,X,[(-14,22,18),(10,32,25),(55,40,21),(84,36,17)],24,.8)
    loft(hand, shell,add(o,scale(side,12)),axis,X,[(9,21,9),(16,28,13),(52,36,11),(70,30,7)],20,.83)
    front = unit(cross(side,axis))
    front = scale(front,sign)
    for j,extent in enumerate((59,72,77,69)):
        start = add(o,scale(axis,72),scale(front,(j-1.5)*17))
        loft(hand, trim, start,finger_axis,front,[(0,8.4,11),(32,8.2,9),(extent-6,7,8),(extent,4,4)],12)
    loft(hand, trim, add(o,scale(axis,25),scale(front,27)),unit(add(axis,scale(front,.5),scale(side,-.55))),
         front, [(-3,10,9),(18,14,14),(53,12,10),(66,6,6)],16)
    # Sole, heel, midfoot, toe cap. Foot fit in Studio uses these exact ground bounds.
    foot = leg+2
    x,_,z = heads[foot]
    o = (x,0,z)
    a,b,c = delta(tails[foot],heads[foot])
    forward = unit((a,0,c))
    ball(foot,core,heads[foot],(35,36,35))
    for bone,origin,extent in [(foot,30,104),(foot+1,166,39)]:
        base = add(o,scale(forward,origin))
        loft(bone,core,base,Y,forward,[(0,extent-6,43),(3,extent,49),(16,extent,50),(20,extent-2,49)],32,.67)
        if bone==foot:
            loft(bone,shell,base,Y,forward,[(15,100,48),(22,104,50),(37,99,49),(55,82,46,-12),
                (81,56,40,-32),(88,47,38,-32),(91,39,34,-32,.72)],32,.73)
            loft(bone,tag,base,Y,forward,[(20,104,50),(22,105,51),(27,105,51),(28,104,50)],32,.73)
        else:
            loft(bone,shell,base,Y,forward,[(16,39,49),(24,40,50),(40,36,46,-3),(47,26,39,-8)],28,.72)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torso()
    limbs(-1)
    limbs(1)
    assert len(points) <= 65536 and set(links) == set(range(18))
    edges = Counter()
    for a,b,c in triangles:
        assert links[a] == links[b] == links[c]
        assert finishes[a][0] == finishes[b][0] == finishes[c][0]
        assert length(cross(delta(points[b],points[a]),delta(points[c],points[a]))) > 1e-11
        edges.update(((a,b),(b,c),(c,a)))
    assert all(n == 1 and edges[b,a] == 1 for (a,b),n in edges.items())
    mesh = bytearray(pack("<8s4I", b"NBSBODY1",len(points),len(triangles),18,0) + rig)
    for p in points:
        mesh.extend(pack("<3f",*p))
    for bone in links:
        mesh.extend(bytes((bone,0,0,0)))
    mesh.extend(bytes((255,0,0,0))*len(points))
    for tri in triangles:
        mesh.extend(pack("<3H",*tri))
    paint = pack("<8sI",b"NBSCOAT1",len(points)) + bytes(v for row in finishes for v in row)
    args.output.mkdir(exist_ok=True, parents=True)
    for suffix, data in [("nbsbody",mesh),("nbsshade",paint)]:
        path = args.output / ("mannequin."+suffix)
        path.write_bytes(data)
        print(sha256(data).hexdigest(),path)
    print(len(points),"vertices",len(triangles),"triangles")


if __name__ == "__main__":
    main()

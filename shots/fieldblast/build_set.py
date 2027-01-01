"""Field with the blast's backdrop. After `stoked match camera` and make_plate.py:
blender -b --python shots/fieldblast/build_set.py        writes set.blend beside this file"""
import json, os, sys
import bpy
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D + "/../../io/blender")
from footage import Footage
bpy.ops.wm.read_factory_settings(use_empty=True)
F = Footage(D + "/match/camera.json")
F.start(1920)
S = bpy.context.scene
S.frame_start, S.frame_end = 1, 139        # the charge goes off before the film begins: film frame 1 is frame 5 here (Blender has no frames below 0)
blast = F.on_ground(852, 692)
print("BLAST", blast, "depth", F.depth(blast), "m/px", F.depth(blast) / F.focal[0])
for p in ((620, 692), (1140, 692), (852, 165), (890, 470)):
    print(p, F.on_plane(*p, blast, (0, -1, 0)))
F.backdrop(600)
me = bpy.data.meshes.new("Ground")
me.from_pydata([(-200, 90, 0), (200, 90, 0), (200, 300, 0), (-200, 300, 0), (-200, 90, -1), (200, 90, -1), (200, 300, -1), (-200, 300, -1)], [],
               [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
g = bpy.data.objects.new("Ground", me)
S.collection.objects.link(g)
F.on(g)
front = np.load(D + "/match/front.npz")
F.front(front["light"], front["cover"])
# `stoked match light` reads a deep blue, dim zenith out of a burnt-out sky; the lit side of the cloud says bright overcast.
F.lit = {"horizon": [4.4, 4.5, 4.6], "zenith": [2.4, 2.8, 3.4], "sun": None}
F.light()
bpy.ops.wm.save_as_mainfile(filepath=D + "/set.blend")

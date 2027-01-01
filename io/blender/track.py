"""Follow features through a clip with Blender's motion tracker, or solve a moving camera from chosen tracks.

blender -b --factory-startup --python track.py -- follow CLIP TRACKS.npz
blender -b --factory-startup --python track.py -- solve CLIP TRACKS.npz SOLVED.npz FOCAL_PX [fixed]

Run by `stoked match camera`; needs no window.
"""
import sys

import bpy
import numpy as np


def open_clip(path):
    """The clip, and a context in which Blender's clip operators run without a window."""
    clip = bpy.data.movieclips.load(path)
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.type = "CLIP_EDITOR"
    space = area.spaces.active
    space.clip, space.mode = clip, "TRACKING"
    region = next(r for r in area.regions if r.type == "WINDOW")
    S = bpy.context.scene
    S.frame_start, S.frame_end = 1, clip.frame_duration
    return clip, dict(window=window, area=area, region=region, space_data=space)


def follow(path, out):
    clip, where = open_clip(path)
    w, h = clip.size
    n, scene, tracks = clip.frame_duration, bpy.context.scene, clip.tracking.tracks
    t = clip.tracking.settings
    unit = max(w, h) / 1280
    t.default_pattern_size, t.default_search_size = max(11, int(19 * unit)), max(31, int(61 * unit))
    t.default_motion_model, t.default_pattern_match = "Loc", "KEYFRAME"
    t.default_correlation_min, t.default_margin, t.use_default_brute = 0.88, int(8 * unit), True
    apart = max(w, h) / 34
    every = max(6, min(24, n // 6))
    crowded = set()                       # found where an older track already is
    with bpy.context.temp_override(**where):
        for start in range(1, n, every):
            scene.frame_set(start)
            where["space_data"].clip_user.frame_current = start
            live = [m.co.copy() for k in tracks if k.name not in crowded and (m := k.markers.find_frame(start)) and not m.mute]
            bpy.ops.clip.select_all(action="DESELECT")
            old = {k.name for k in tracks}
            bpy.ops.clip.detect_features(placement="FRAME", margin=int(12 * unit), threshold=0.004, min_distance=int(apart * .8))
            for k in [k for k in tracks if k.name not in old]:
                c = k.markers.find_frame(start).co
                if any(np.hypot((c.x - o.x) * w, (c.y - o.y) * h) < apart for o in live):
                    crowded.add(k.name)
            new = {k.name for k in tracks} - old - crowded
            for k in tracks:
                k.select = k.name in new
            if new:
                bpy.ops.clip.track_markers(backwards=False, sequence=True)
    # Pixels from the top left; NaN where a track is lost.
    kept = [k for k in tracks if k.name not in crowded]
    xy = np.full((len(kept), n, 2), np.nan, np.float32)
    for i, k in enumerate(kept):
        for m in k.markers:
            if not m.mute and 1 <= m.frame <= n:
                xy[i, m.frame - 1] = m.co.x * w, (1 - m.co.y) * h
    np.savez(out, xy=xy, size=(w, h))
    print(f"FOLLOWED {len(kept)} features over {n} frames")


def solve(path, tracks_file, out, focal, refine):
    clip, where = open_clip(path)
    w, h = clip.size
    xy = np.load(tracks_file)["xy"]
    c = clip.tracking.camera
    c.units, c.sensor_width, c.pixel_aspect = "PIXELS", 36, 1
    c.focal_length_pixels = focal
    c.principal_point_pixels = w / 2, h / 2
    for i, path_xy in enumerate(xy):
        k = clip.tracking.tracks.new(name=str(i), frame=1)
        for m in list(k.markers)[1:]:
            k.markers.delete_frame(m.frame)
        seen = np.flatnonzero(np.isfinite(path_xy[:, 0]))
        for f in seen:
            m = k.markers.insert_frame(int(f) + 1)
            m.co = path_xy[f, 0] / w, 1 - path_xy[f, 1] / h
        if 0 not in seen:
            k.markers.delete_frame(1)
    s = clip.tracking.settings
    s.use_tripod_solver = False
    s.use_keyframe_selection = True
    s.refine_intrinsics_focal_length = refine
    with bpy.context.temp_override(**where):
        bpy.ops.clip.solve_camera()
    r = clip.tracking.reconstruction
    if not r.is_valid:
        raise SystemExit("SOLVE FAILED")
    n = clip.frame_duration
    poses = np.full((n, 4, 4), np.nan)
    for x in r.cameras:
        if 1 <= x.frame <= n:
            poses[x.frame - 1] = np.array(x.matrix)
    points = np.array([np.array(k.bundle) if k.has_bundle else [np.nan] * 3 for k in clip.tracking.tracks])
    order = [int(k.name) for k in clip.tracking.tracks]
    points = points[np.argsort(order)]
    np.savez(out, poses=poses, points=points, focal=c.focal_length_pixels, error=r.average_error)
    print(f"SOLVED error {r.average_error:.3f} px, focal {c.focal_length_pixels:.1f} px")


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    if a[0] == "follow":
        follow(a[1], a[2])
    else:
        solve(a[1], a[2], a[3], float(a[4]), a[5:] != ["fixed"])

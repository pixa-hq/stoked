"""Film against render, by eye and by number.

  stoked side pairs  FILM RENDER OUT.png --frames 6,12,20 [--crop x,y,w,h] [--columns 4] [--width 600]
  stoked side curves FILM RENDER --frames 1-60 [--sky x,y,w,h ...] [--below 0.37] [--clean 1]
  stoked side motion FILM RENDER --frames 60-200 [--crop x,y,w,h] [--grid 3x2]

FILM and RENDER are each a video, or a folder of NNNN.png. --start is the second of a film video where frame 1 of the render is
(default 0), --fps the render's speed (default 24). Frames count from 1; `1-60:3` is every third. Crops are shares of the picture, 0 to 1.

pairs   film and render next to each other, enlarged; several renders go in as A,B,C. Look at every third frame of the first two seconds:
        stills far apart hide things that pop up.
curves  per frame: contrast in the changed part of the picture, fine (2-4 px of 960) and middle (8-16 px), in percent; then how much
        of the picture changed since frame --clean, in percent, and that part's width and height in pixels of 960.
        --sky names pieces of open sky that the effect never reaches. What they brighten or darken by is taken off first.
        Without it, moving clouds count as dust: the T-Tower film went from 40 to 70 percent that way.
motion  which way things move in each cell, in pixels of 960 a second, by following patches over 3 frames.
        `stoked compare` gives the same as `streams` for whole clips; this one takes any frames and any part.
"""
import argparse, os, subprocess, sys
import numpy as np

W = 960


def frames(text):
    out = []
    for part in text.split(','):
        part, _, step = part.partition(':')
        a, _, b = part.partition('-')
        out += range(int(a), int(b or a) + 1, int(step or 1))
    return out


def shares(text):
    v = [float(x) for x in text.split(',')]
    if len(v) != 4 or v[2] <= 0 or v[3] <= 0 or min(v) < 0 or v[0] + v[2] > 1.0001 or v[1] + v[3] > 1.0001:
        raise argparse.ArgumentTypeError(f'{text}: give x,y,w,h as shares of the picture, 0 to 1')
    return v


def ffmpeg(*args):
    r = subprocess.run(['ffmpeg', '-v', 'error', *args], capture_output=True)
    if r.returncode:
        sys.exit(r.stderr.decode().strip() or 'ffmpeg failed')
    return r.stdout


class Clip:
    def __init__(self, path, start, fps):
        self.path, self.start, self.fps, self.folder = path, start, fps, os.path.isdir(path)
        first = path if not self.folder else next((os.path.join(path, f) for f in sorted(os.listdir(path)) if f[:-4].isdigit() and f.endswith('.png')), '')
        if not os.path.isfile(first):
            sys.exit(f'{path}: no such clip or folder of NNNN.png')
        size = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', first], capture_output=True, text=True).stdout
        self.w, self.h = [int(v) for v in size.strip().split('x')[:2]]
        self.first, self.kept = first, {}

    def read(self, wanted, w, h, crop=None, color=False):
        """{frame: picture} at w x h, a crop taken first."""
        f = f"crop=iw*{crop[2]}:ih*{crop[3]}:iw*{crop[0]}:ih*{crop[1]}," if crop else ''
        f += f'scale={w}:{h}:flags=area,format={"rgb24" if color else "gray"}'
        deep = 3 if color else 1
        shape, out = (h, w, 3) if color else (h, w), {}
        if self.folder:
            for n in wanted:
                p = os.path.join(self.path, f'{n:04d}.png')
                if not os.path.isfile(p):
                    sys.exit(f'{p} is missing')
                out[n] = np.frombuffer(ffmpeg('-i', p, '-vf', f, '-f', 'rawvideo', '-'), np.uint8)[:w * h * deep].reshape(shape)
            return out
        a, b = min(wanted), max(wanted)
        # fps first, from the start of our frame 1, so that a 60 fps film gives the frames nearest to ours.
        f = f'trim=start={self.start},setpts=PTS-STARTPTS,fps={self.fps},select=between(n\\,{a - 1}\\,{b - 1}),' + f
        raw = np.frombuffer(ffmpeg('-i', self.path, '-vf', f, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'), np.uint8)
        raw = raw[:len(raw) // (w * h * deep) * (w * h * deep)].reshape(-1, *shape)
        for n in wanted:
            if n - a >= len(raw):
                sys.exit(f'{self.path} ends before frame {n}')
            out[n] = raw[n - a]
        return out


def blur(x, k):
    """Mean over 2k by 2k pixels."""
    for ax in (0, 1):
        c = np.cumsum(np.pad(x, [(k, k) if i == ax else (0, 0) for i in (0, 1)], mode='edge'), axis=ax, dtype=np.float64)
        n = c.shape[ax]
        x = (np.take(c, range(2 * k, n), ax) - np.take(c, range(0, n - 2 * k), ax)) / (2 * k)
    return x


def pairs(o, film):
    renders = [Clip(p, 0, o.fps) for p in o.render.split(',')]
    aspect = film.w * (o.crop[2] if o.crop else 1) / (film.h * (o.crop[3] if o.crop else 1))
    w, h = o.width // 2 * 2, round(o.width / aspect / 2) * 2
    sets = [c.read(o.frames, w, h, o.crop, True) for c in (film, *renders)]
    tiles = [s[n] for n in o.frames for s in sets]
    cols = o.columns or 2 * len(sets)
    if cols % len(sets):
        sys.exit(f'--columns must be a multiple of {len(sets)}, or film and render come apart')
    sheet = np.zeros((-(-len(tiles) // cols) * h, cols * w, 3), np.uint8)
    for i, t in enumerate(tiles):
        y, x = i // cols * h, i % cols * w
        sheet[y:y + h, x:x + w] = t
    p = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{sheet.shape[1]}x{sheet.shape[0]}', '-i', '-', '-frames:v', '1', '-update', '1', o.out], input=sheet.tobytes())
    if p.returncode:
        sys.exit(1)
    print(f'{o.out}: {" | ".join(["film", *o.render.split(",")])}, frames {",".join(map(str, o.frames))}, {cols // len(sets)} to a row')


def curves(o, film):
    h = round(W * film.h / film.w / 2) * 2
    rows = []
    for c in (film, Clip(o.render, 0, o.fps)):
        pics = c.read(sorted({o.clean, *o.frames}), W, h)
        base = blur(pics[o.clean].astype(np.float32), 4)[:h, :W]
        lit = np.clip((base - 60) / 60, 0, 1)   # a change of the sky's light shows in bright parts, hardly in dark ones
        col = []
        for n in o.frames:
            f = pics[n].astype(np.float32)
            b1, b2, b4, b8 = (blur(f, k)[:h, :W] for k in (1, 2, 4, 8))
            diff = b4 - base
            if o.sky:
                diff = diff - lit * np.mean([diff[int(y * h):int((y + t) * h), int(x * W):int((x + s) * W)].mean() for x, y, s, t in o.sky])
            m = np.abs(diff) > 12
            m[:int(o.below * h)] = False
            if m.sum() < 50:
                col.append([0] * 5)
                continue
            y, x = np.nonzero(m)
            span = lambda a: np.ptp(np.percentile(a, [3, 97]))
            col.append([(np.abs(b1 - b2) / (b8 + 1))[m].mean() * 100, (np.abs(b4 - b8) / (b8 + 1))[m].mean() * 100, m.mean() * 100, span(x), span(y)])
        rows.append(col)
    print('frame |  fine film ours |   mid film ours |  area film ours | width film ours | height film ours   (* more than 25% off)')
    for n, a, b in zip(o.frames, *rows):
        off = lambda p, q: '*' if abs(q - p) > 0.25 * max(p, 1e-9) else ' '
        print(f'{n:5d} | ' + ' | '.join((f'{p:6.2f} {q:6.2f} {off(p, q)} ' if i < 3 else f'{p:6.0f} {q:6.0f} {off(p, q)} ') for i, (p, q) in enumerate(zip(a, b))))


def motion(o, film):
    gap, S, R = 3, 32, 16
    aspect = film.w * (o.crop[2] if o.crop else 1) / (film.h * (o.crop[3] if o.crop else 1))
    w = round(W * (o.crop[2] if o.crop else 1) / 2) * 2
    h = round(w / aspect / 2) * 2
    if min(w, h) < 2 * R + S:
        sys.exit('--crop is too small to follow anything in it')
    nx, ny = (int(v) for v in o.grid.split('x'))
    starts, found = o.frames[::4] if len(o.frames) > 8 else o.frames, []
    for c in (film, Clip(o.render, 0, o.fps)):
        pics = {n: p.astype(np.float32) for n, p in c.read(sorted({m for n in starts for m in (n, n + gap)}), w, h, o.crop).items()}
        cells = {}
        for n in starts:
            for cy in range(R, h - S - R + 1, 28):
                for cx in range(R, w - S - R + 1, 28):
                    p, q = pics[n][cy:cy + S, cx:cx + S], pics[n + gap]
                    if p.std() < 5 or np.abs(q[cy:cy + S, cx:cx + S] - p).mean() < 1.5:
                        continue            # flat, or standing still
                    one, best = (p - p.mean()) / p.std(), (-1, 0, 0)
                    for dy in range(-R, R + 1, 2):
                        for dx in range(-R, R + 1, 2):
                            v = q[cy + dy:cy + dy + S, cx + dx:cx + dx + S]
                            like = ((v - v.mean()) / (v.std() + 1e-3) * one).mean()
                            if like > best[0]:
                                best = (like, dx, dy)
                    if best[0] > 0.85:
                        cells.setdefault(((cy + S // 2) * ny // h, (cx + S // 2) * nx // w), []).append(best[1:])
        found.append({k: (np.mean(v, 0) / gap * o.fps, len(v)) for k, v in cells.items()})
    print('row column (from the top left) | film: right, up (patches) | ours: right, up (patches)')
    for k in sorted(set(found[0]) | set(found[1])):
        print(f'{k[0] + 1} {k[1] + 1} | ' + ' | '.join(f'{f[k][0][0]:+7.1f} {-f[k][0][1]:+7.1f} ({f[k][1]})' if k in f else '    nothing moves' for f in found))


p = argparse.ArgumentParser(prog="stoked side", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('do', choices=('pairs', 'curves', 'motion'))
p.add_argument('film'); p.add_argument('render'); p.add_argument('out', nargs='?')
p.add_argument('--frames', type=frames, required=True)
p.add_argument('--start', type=float, default=0); p.add_argument('--fps', type=float, default=24)
p.add_argument('--crop', type=shares); p.add_argument('--columns', type=int); p.add_argument('--width', type=int, default=600)
p.add_argument('--sky', type=shares, action='append'); p.add_argument('--below', type=float, default=0, help='leave out the picture above this share of its height')
p.add_argument('--clean', type=int, default=1, help='a frame from before the effect'); p.add_argument('--grid', default='3x2')
o = p.parse_args()
if o.do == 'pairs' and not o.out:
    p.error('pairs needs OUT.png')
{'pairs': pairs, 'curves': curves, 'motion': motion}[o.do](o, Clip(o.film, o.start, o.fps))

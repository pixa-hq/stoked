"""Pictures of EXR files on stdout, for `stoked`: width and height as 32-bit numbers, then red, green, blue as floats, top row first.
A file with layers holds the finished picture as the layer named Picture; one without them is the picture.
With --apart as the first argument the file must have layers, and each pixel has 11 numbers: Picture, Effect, Alpha, Front, FrontAlpha; 0 where there is no footage in front."""
import sys

import numpy as np
import OpenImageIO as oiio

apart = sys.argv[1:2] == ["--apart"]
APART = [(n, c) for n, cs in (("Picture", "RGB"), ("Effect", "RGB"), ("Alpha", "V"), ("Front", "RGB"), ("FrontAlpha", "V")) for c in cs]


def layers(f, path):
    """All channels asked for, from whatever parts of the file they are in."""
    found, part = {}, 0
    while f.seek_subimage(part, 0):
        spec = f.spec()
        a = f.read_image("float").reshape(spec.height, spec.width, -1)
        for i, n in enumerate(spec.channelnames):
            ends = n.split(".")
            found |= {(want, c): a[..., i] for want, c in APART if want in ends[:-1] and ends[-1] == c}
        part += 1
    if missing := [n for n in APART[:7] if n not in found]:
        raise SystemExit(f"{path}: has no layer {missing[0][0]}; it was drawn without --layers")
    return np.stack([found.get(n, np.zeros_like(found[APART[0]])) for n in APART], -1)


def picture(f, path):
    part, at = 0, None
    while at is None and f.seek_subimage(part, 0):
        spec = f.spec()
        ends = [n.split(".") for n in spec.channelnames]
        for want in ("Picture", None):
            found = [next((i for i, n in enumerate(ends) if n[-1] == c and (want is None and len(n) == 1 or want in n)), None) for c in "RGB"]
            if None not in found:
                at = found
                break
        part += 1
    if at is None:
        raise SystemExit(f"{path}: no picture in it")
    return f.read_image("float").reshape(spec.height, spec.width, -1)[..., at]


for path in sys.argv[1 + apart:]:
    f = oiio.ImageInput.open(path)
    if f is None:
        raise SystemExit(f"{path}: {oiio.geterror()}")
    a = (layers if apart else picture)(f, path)
    sys.stdout.buffer.write(np.array([a.shape[1], a.shape[0]], "<u4").tobytes())
    sys.stdout.buffer.write(a.astype("<f4").tobytes())
    f.close()

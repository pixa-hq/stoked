"""Camera mathematics for matching footage: numpy only, no Blender.

Pixels count from the top left. A camera looks down its own -Z with +Y up, as in Blender. `R` turns
camera directions into world directions; the world has Z up.
"""
import numpy as np

from footage import pixels, rays, unit


def most(err, share=.8):
    """Per track, the error that `share` of its sightings stay below; NaN if it has none."""
    s = np.sort(err, axis=1)                          # NaN goes last
    n = np.isfinite(err).sum(1)
    return np.where(n > 0, s[np.arange(len(s)), np.maximum(np.ceil(share * n).astype(int) - 1, 0)], np.nan)


def turn(a, b, w):
    """The rotations R[t] that best carry a[i] onto b[i, t], weighted by w[i, t]."""
    m = np.einsum("itk,ij,it->tkj", b, a, w)
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= d[:, None]
    return u @ vt


def nodal(xy, f, c, tol, ref=0, zoom=False, start=None, rounds=25):
    """Fit a camera that only turns (and may zoom). Returns rotations from the reference frame's directions
    to each frame's, focal lengths, per-sighting errors in pixels and which tracks stand still."""
    seen = np.isfinite(xy[..., 0])
    n, T = seen.shape
    fs = np.full(T, float(f)) if start is None else start[1].copy()
    rng = np.random.default_rng(1)
    if start is None:
        # Chain frame to frame, trusting whatever most tracks agree on.
        R = np.zeros((T, 3, 3)); R[ref] = np.eye(3)
        d = unit(rays(np.nan_to_num(xy), f, c))
        for order in (range(ref + 1, T), range(ref - 1, -1, -1)):
            for t in order:
                s = t - 1 if t > ref else t + 1
                both = np.flatnonzero(seen[:, s] & seen[:, t])
                if len(both) < 4:             # nothing to go by: hold still
                    R[t] = R[s]
                    continue
                a, b = d[both, s], d[both, t]
                pick = rng.integers(0, len(both), (200, 2))
                best = None
                pairs = np.zeros((200, len(both)))
                pairs[np.arange(200)[:, None], pick] = 1
                r = turn(a, np.repeat(b[:, None], 200, 1), pairs.T)
                err = f * np.linalg.norm(np.einsum("kij,nj->kni", r, a) - b, axis=-1)
                k = np.argmax((err < tol).sum(1))
                inside = err[k] < tol
                best = turn(a, b[:, None], inside[:, None].astype(float))[0] if inside.sum() >= 3 else r[k]
                R[t] = best @ R[s]
    else:
        R = start[0].copy()
    err = None
    for k in range(rounds):
        soft = max(tol, 30 * tol * 0.6 ** k) if start is None else tol
        d = unit(rays(np.nan_to_num(xy), fs[None, :], c))
        # Where each track points, seen from the reference frame: robust mean over its life.
        back = np.einsum("tji,ntj->nti", R, d)
        w = seen.astype(float) if err is None else np.where(seen, 1 / (1 + (np.nan_to_num(err, nan=1e3) / soft) ** 2) ** 2, 0)
        land = unit(np.einsum("nti,nt->ni", back, w + 1e-9 * seen) + 1e-12)
        cam = np.einsum("tij,nj->nti", R, land)
        err = np.where(seen, np.linalg.norm(pixels(cam, fs[None, :], c) - xy, axis=-1), np.nan)
        # A track that ever leaves its place is not part of the still world.
        still = most(err) < 2 * soft if k > 2 else np.ones(n, bool)
        w = np.where(seen & still[:, None], 1 / (1 + (np.nan_to_num(err, nan=1e3) / soft) ** 2) ** 2, 0)
        held = w.sum(0) < 2.5
        if held.mean() > .5 or held[ref]:
            return None
        R = np.where(held[:, None, None], R, turn(land, d, w))
        R = np.einsum("tij,jk->tik", R, R[ref].T)
        if zoom:
            q = pixels(np.einsum("tij,nj->nti", R, land), 1.0, (0, 0))
            o = xy - np.asarray(c)
            q, o = np.nan_to_num(q), np.nan_to_num(o)
            g = (w * (q * o).sum(-1)).sum(0) / (w * (q * q).sum(-1)).sum(0)
            fs = np.where(held, f, g * f / g[ref])
    return R, fs, err, still, held


def turning_camera(xy, size, tol, focal=None, ref=0):
    """Best turning-only camera, its focal length and how well the turning pins that down."""
    c = np.array(size) / 2
    guess = focal or 1.1 * max(size)
    fit = nodal(xy, guess, c, tol, ref)
    if fit is None or fit[3].sum() < 6:
        return None
    if focal:
        best, low, high = focal, focal * .97, focal * 1.03
    else:
        # Try a range of lenses on a thinned copy. Every track counts, up to a limit each: judging only
        # those that fit the guess would favor the guess.
        some = np.arange(ref % max(1, xy.shape[1] // 40), xy.shape[1], max(1, xy.shape[1] // 40))
        near = np.flatnonzero(most(fit[2]) < 12 * tol)
        long = near[np.argsort(-np.isfinite(xy[near][:, some, 0]).sum(1), kind="stable")[:260]]
        sub, at = xy[long][:, some], int(np.searchsorted(some, ref))
        tries = max(size) * np.geomspace(0.5, 6, 21)
        costs = []
        for f in tries:
            r = nodal(sub, f, c, tol, at, start=(rescale(fit[0][some], guess, f), np.full(len(some), f)), rounds=14)
            costs.append(np.full(len(sub), np.nan) if r is None else np.nansum(np.minimum(np.nan_to_num(r[2]) / tol, 3) ** 2, axis=1))
        costs = np.array(costs)

        def lowest(total):
            k = int(np.nanargmin(total))
            if k in (0, len(tries) - 1):
                return tries[k]
            a, b, d = total[k - 1:k + 2]
            return np.exp(np.log(tries[k]) + np.log(tries[1] / tries[0]) * .5 * (a - d) / (a - 2 * b + d + 1e-12))
        best = float(lowest(costs.sum(1)))
        # How much the answer depends on which tracks happened to be found.
        rng = np.random.default_rng(5)
        spread = [lowest(costs[:, rng.integers(0, len(sub), len(sub))].sum(1)) for _ in range(200)]
        low, high = np.percentile(spread, [5, 95])
        # A lens that hardly changes the fit is not pinned down, whatever the tracks agree on.
        total = costs.sum(1)
        flat = tries[total < np.nanmin(total) * 1.03]
        low, high = min(low, flat.min(), best * .97), max(high, flat.max(), best * 1.03)
    out = nodal(xy, best, c, tol, ref, start=(rescale(fit[0], guess, best), np.full(xy.shape[1], best)))
    if out is None:
        return None
    R, fs, err, still, held = out
    wide = nodal(xy, best, c, tol, ref, zoom=True, start=(R, fs))
    zoomed = False
    if wide is not None and np.ptp(wide[1]) / best > .02:
        a, b = np.nanmedian(err[still]), np.nanmedian(wide[2][wide[3]])
        if b < .7 * a or wide[3].sum() > 1.3 * still.sum():
            R, fs, err, still, held = wide
            zoomed = True
    return dict(R=R, focal=fs, err=err, still=still, low=float(low), high=float(high), zoomed=zoomed, best=best, held=held)


def rescale(R, a, b):
    """Turns found with focal length a, as they would be with b: small turns move pixels by f times the angle."""
    q = np.array([axis_angle(r) for r in R]) * [a / b, a / b, 1]
    return np.array([from_axis(v) for v in q])


def axis_angle(r):
    c = np.clip((np.trace(r) - 1) / 2, -1, 1)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = np.linalg.norm(v)
    return v * 0 if s < 1e-12 else v / s * np.arctan2(s / 2, c)


def from_axis(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def epipolar(a, b, tol, tries=400, seed=3):
    """Which pairs of sightings fit one rigid world seen from two places (normalized 8-point, RANSAC)."""
    n = len(a)
    if n < 12:
        return np.zeros(n, bool)

    def normal(p):
        m, s = p.mean(0), np.sqrt(2) / (np.linalg.norm(p - p.mean(0), axis=1).mean() + 1e-9)
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    A, B = normal(a), normal(b)
    ha, hb = np.c_[a, np.ones(n)], np.c_[b, np.ones(n)]
    x, y = ha @ A.T, hb @ B.T
    rows = (y[:, :, None] * x[:, None, :]).reshape(n, 9)

    def fit(sel):
        F = np.linalg.svd(rows[sel])[2][..., -1, :].reshape(*np.shape(sel)[:-1], 3, 3)
        u, s, vt = np.linalg.svd(F)
        s[..., 2] = 0
        return B.T @ (u * s[..., None, :]) @ vt @ A

    def error(F):
        l, m = np.einsum("...ij,nj->...ni", F, ha), np.einsum("...ji,nj->...ni", F, hb)
        e = np.abs((np.einsum("ni,...ni->...n", hb, l)))
        return e / np.sqrt(l[..., 0] ** 2 + l[..., 1] ** 2 + m[..., 0] ** 2 + m[..., 1] ** 2 + 1e-18)
    rng = np.random.default_rng(seed)
    pick = np.argsort(rng.random((tries, n)), axis=1)[:, :8]
    e = error(fit(pick))
    inside = e[np.argmax((e < tol).sum(1))] < tol
    for _ in range(3):
        if inside.sum() < 10:
            break
        inside = error(fit(np.flatnonzero(inside))) < tol
    return inside


def rigid_tracks(xy, tol):
    """Share of sighting pairs in which each track moves with the rigid world, camera moving."""
    seen = np.isfinite(xy[..., 0])
    n, T = seen.shape
    yes, asked = np.zeros(n), np.zeros(n)
    for gap in {max(2, T // 12), max(3, T // 5)}:
        for s in range(0, T - gap, max(1, gap // 2)):
            both = np.flatnonzero(seen[:, s] & seen[:, s + gap])
            if len(both) < 12:
                continue
            ok = epipolar(xy[both, s], xy[both, s + gap], tol)
            yes[both] += ok; asked[both] += 1
    return np.where(asked > 0, yes / np.maximum(asked, 1), 0), asked


def triangulate(xy, R, P, f, c):
    """Points in the world from sightings; R camera to world, P positions, f per frame."""
    d = np.einsum("tij,ntj->nti", R, unit(rays(np.nan_to_num(xy), f[None, :], c)))
    w = np.isfinite(xy[..., 0]) & np.isfinite(P[:, 0])[None]
    m = np.eye(3) - d[..., None] * d[..., None, :]
    A = np.einsum("ntij,nt->nij", m, w.astype(float))
    b = np.einsum("ntij,tj,nt->ni", m, np.nan_to_num(P), w.astype(float))
    return np.linalg.solve(A + 1e-12 * np.eye(3), b[..., None])[..., 0]


def reproject(X, R, P, f, c):
    return pixels(np.einsum("tji,ntj->nti", R, X[:, None] - P[None]), f[None, :], c)


def least(fun, x, steps=60):
    """Levenberg-Marquardt with a numeric slope. Returns the answer and its covariance."""
    x, lam = np.array(x, float), 1e-3
    r = fun(x)
    for _ in range(steps):
        J = np.stack([(fun(x + h) - r) / 1e-6 for h in np.eye(len(x)) * 1e-6], -1)
        A, g = J.T @ J, J.T @ r
        while lam < 1e9:
            new = x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            rn = fun(new)
            if rn @ rn <= r @ r:
                break
            lam *= 4
        else:
            break
        done = r @ r - rn @ rn < 1e-10 * (r @ r + 1e-12)
        x, r, lam = new, rn, max(lam / 6, 1e-9)
        if done:
            break
    J = np.stack([(fun(x + h) - r) / 1e-6 for h in np.eye(len(x)) * 1e-6], -1)
    return x, np.linalg.pinv(J.T @ J), r


def upright(hints, size, focal, spread, noise=1.5):
    """Focal length and which way is up in one frame, from lines a person or agent marked in it.

    `vertical` and `level` are lists of [x1, y1, x2, y2]; every `level` line may point its own way unless
    it is inside a list of parallel ones. `even` is a list of columns of points at equal heights apart, such
    as the same sill on every storey. `horizon` is a row or a line. `focal` and `spread` (in log units)
    are what is already known. Returns focal, up in the camera's frame, and one-sigma doubts.
    """
    c = np.array(size) / 2
    vertical = [np.array(l, float).reshape(2, 2) for l in hints.get("vertical", [])]
    level = [[np.array(m, float).reshape(2, 2) for m in (l if np.ndim(l[0]) else [l])] for l in hints.get("level", [])]
    horizon = hints.get("horizon")
    if horizon is not None:
        horizon = np.array([[0, horizon], [size[0], horizon]] if np.ndim(horizon) == 0 else horizon, float).reshape(2, 2)
    square = bool(hints.get("square")) and len(level) == 2

    def up(x):
        a, b = x[1], x[2]                 # pitch up, roll
        return np.array([np.sin(b) * np.cos(a), np.cos(b) * np.cos(a), np.sin(a)])

    def along(line, v, f):
        """Pixels by which a line's end misses the image of direction v through its middle."""
        m = line.mean(0)
        d = rays(m, f, c)
        a, b = pixels(d + 1e-4 * v, f, c), pixels(d - 1e-4 * v, f, c)
        t = unit(a - b)
        e = line[1] - m
        return e[0] * t[1] - e[1] * t[0]

    even = [np.array(g, float) for g in hints.get("even", [])]

    def miss(x):
        f, u = np.exp(x[0]), up(x)
        r = [(x[0] - np.log(focal)) / spread, x[1] / 0.6, x[2] / 0.12]   # cameras are mostly held level
        r += [along(l, u, f) / noise for l in vertical]
        if horizon is not None:
            r += [f * float(rays(p, f, c) @ u) / noise / 2 for p in horizon]
        side = unit(np.cross(np.array([0, 0, 1.0]), u) + 1e-12)
        fore = np.cross(u, side)
        for k, group in enumerate(level):
            y = x[3] + np.pi / 2 if square and k == 1 else x[3 + k]
            r += [along(l, np.cos(y) * side + np.sin(y) * fore, f) / noise for l in group]
        for g, (x0, y0, pace) in zip(even, np.reshape(x[3 + count:], (-1, 3))):
            k = np.arange(len(g))[:, None]
            r += ((pixels(rays((x0, y0), f, c) + k * pace * u, f, c) - g) / noise).ravel().tolist()
        return np.array(r)
    best = None
    count = 0 if not level else 1 if square else len(level)
    # The heading of each set of level lines has several false valleys: try a few.
    starts = [[]]
    for _ in range(count):
        starts = [s + [y] for s in starts for y in np.arange(0, np.pi, np.pi / (6 if count < 3 else 3))]
    first = [v for g in even for v in (*g[0], (g[0, 1] - g[-1, 1]) / (len(g) - 1) / focal)]
    for s in starts:
        x, cov, r = least(miss, [np.log(focal), 0, 0, *s, *first])
        if best is None or r @ r < best[2] @ best[2]:
            best = x, cov, r
    x, cov, r = best
    sd = np.sqrt(np.maximum(np.diag(cov), 0))
    marks = (r[3:] * noise).tolist()
    return dict(focal=float(np.exp(x[0])), up=up(x), focal_doubt=float(sd[0]), tilt_doubt=float(np.degrees(np.hypot(sd[1], sd[2]))), misses=marks)


def level_frame(up_cam):
    """Camera-to-world turn that puts `up_cam` along Z and looks toward +Y."""
    z = unit(np.asarray(up_cam, float))
    look = np.array([0, 0, -1.0])
    y = unit(look - z * (look @ z))
    return np.stack([np.cross(y, z), y, z])


def standing(foot, top, meters, up_cam, f, c, top_too=False):
    """Distance along the ray through `foot` (as a multiple of its unit-deep ray) of an upright thing this tall."""
    a, b = rays(foot, f, c), rays(top, f, c)
    s, *_ = np.linalg.lstsq(np.stack([a, -b], -1), -meters * unit(up_cam), rcond=None)
    return float(s[1 if top_too else 0])


def skew(v):
    z = np.zeros(v.shape[:-1])
    return np.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], -1).reshape(*v.shape, 3)


def bundle(xy, R, P, X, f, c, tol, steps=40, refine=True):
    """Adjust every camera, every point and the lens together until the sightings fit best (robust, sparse
    Levenberg-Marquardt). R turns camera into world. Returns R, P, X, focal, its one-sigma doubt in log units, errors."""
    n, T = xy.shape[:2]
    i, t = np.nonzero(np.isfinite(xy[..., 0]))
    z = xy[i, t]
    W = np.transpose(R, (0, 2, 1)).copy()            # world to camera
    P, X, g = P.copy(), X.copy(), np.log(f)

    def look(W, P, X, g):
        q = np.einsum("kab,kb->ka", W[t], X[i] - P[t])
        d = np.minimum(q[:, 2], -1e-6)
        F = np.exp(g)
        return q, np.stack([c[0] - F * q[:, 0] / d, c[1] + F * q[:, 1] / d], -1) - z

    def weigh(r):
        return 1 / (1 + (r * r).sum(1) / (2 * tol) ** 2)

    def total(r):
        return np.log1p((r * r).sum(1) / (2 * tol) ** 2).sum()
    lam = 1e-4
    q, r = look(W, P, X, g)
    now = total(r)
    size = 6 * T + 1

    def system():
        F, d, w = np.exp(g), np.minimum(q[:, 2], -1e-6), weigh(r)
        o = np.zeros(len(d))
        D = np.stack([-F / d, o, F * q[:, 0] / d ** 2, o, F / d, -F * q[:, 1] / d ** 2], -1).reshape(-1, 2, 3)
        A = np.concatenate([D @ -skew(q), -D @ W[t]], -1)       # turn in the camera's frame, then move
        B = D @ W[t]
        L = np.stack([-F * q[:, 0] / d, F * q[:, 1] / d], -1) * (1 if refine else 0)
        wa = A * w[:, None, None]
        Hcc = np.zeros((T, 6, 6)); np.add.at(Hcc, t, wa.transpose(0, 2, 1) @ A)
        Hpp = np.zeros((n, 3, 3)); np.add.at(Hpp, i, (B * w[:, None, None]).transpose(0, 2, 1) @ B)
        Hcp = np.zeros((n, T, 6, 3)); Hcp[i, t] = wa.transpose(0, 2, 1) @ B
        Hfp = np.zeros((n, 3)); np.add.at(Hfp, i, np.einsum("ka,kab,k->kb", L, B, w))
        Hcf = np.zeros((T, 6)); np.add.at(Hcf, t, np.einsum("kab,ka->kb", wa, L))
        gc = np.zeros((T, 6)); np.add.at(gc, t, np.einsum("kab,ka->kb", wa, r))
        gp = np.zeros((n, 3)); np.add.at(gp, i, np.einsum("kab,ka,k->kb", B, r, w))
        return Hcc, Hpp, Hcp, Hfp, Hcf, (w * (L * L).sum(1)).sum(), gc, gp, (w * (L * r).sum(1)).sum(), w

    def reduced(H, lam):
        Hcc, Hpp, Hcp, Hfp, Hcf, Hff, gc, gp, gf, _ = H
        e = np.arange(3)
        V = Hpp.copy()
        V[:, e, e] *= 1 + lam
        V[:, e, e] += 1e-9 * np.trace(Hpp, axis1=1, axis2=2)[:, None] + 1e-12
        Vi = np.linalg.inv(V)
        E = np.concatenate([Hcp.reshape(n, 6 * T, 3), Hfp[:, None]], 1)
        EV = E @ Vi
        M = np.zeros((size, size))
        k = np.arange(T)
        M.reshape(size, size)[(6 * k[:, None, None] + np.arange(6)[None, :, None]), (6 * k[:, None, None] + np.arange(6)[None, None])] = Hcc
        M[:-1, -1] = M[-1, :-1] = Hcf.ravel()
        M[-1, -1] = Hff + (0 if refine else 1)
        dg = np.arange(size)
        M[dg, dg] *= 1 + lam
        M -= np.tensordot(EV, E, ((0, 2), (0, 2)))
        b = np.append(gc.ravel(), gf) - np.einsum("nab,nb->a", EV, gp)
        # The first camera stays put.
        M[:6], M[:, :6], b[:6] = 0, 0, 0
        M[dg[:6], dg[:6]] = 1
        return M, b, Vi, E
    for _ in range(steps):
        H = system()
        better = False
        while lam < 1e6:
            M, b, Vi, E = reduced(H, lam)
            try:
                s = -np.linalg.solve(M, b)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            x = -np.einsum("nab,nb->na", Vi, H[7] + np.einsum("nab,a->nb", E, s))
            m = s[:-1].reshape(T, 6)
            W2 = np.stack([from_axis(v) for v in m[:, :3]]) @ W
            new = W2, P + m[:, 3:], X + x, g + np.clip(s[-1], -.2, .2)
            q2, r2 = look(*new)
            then = total(r2)
            if then < now:
                better = True
                break
            lam *= 6
        if not better:
            break
        gain = now - then
        (W, P, X, g), q, r, now, lam = new, q2, r2, then, max(lam / 8, 1e-8)
        if gain < 1e-5 * now:
            break
    H = system()
    M, _, _, _ = reduced(H, 1e-7)
    noise = (H[-1] * (r * r).sum(1)).sum() / max(2 * len(r) - 6 * T - 3 * n, 1)
    # One track's sightings share their error, so they count as few.
    doubt = np.sqrt(max(np.linalg.inv(M)[-1, -1], 0) * noise * len(r) / n) if refine else 0
    err = np.full((n, T), np.nan)
    err[i, t] = np.linalg.norm(r, axis=1)
    return np.transpose(W, (0, 2, 1)), P, X, float(np.exp(g)), float(doubt), err

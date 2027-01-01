"""Evolves fall.json toward the points followed in the film (tracks.json), with `stoked fall` alone: no dust, no pictures.
python3 shots/frameblast/tune_fall.py N [SEED]     from the project's folder; put `../gpu` or so before stoked in RUN if the machine is shared"""
import concurrent.futures as cf, json, math, os, random, shutil, subprocess, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
import make_shot as M
RUN = os.environ.get("RUN", "target/release/stoked").split()
W = os.environ.get("TMPDIR", "/tmp").rstrip("/") + "/tune_fall"
FRAMES = [71, 81, 91, 101, 111, 121, 131, 141, 151, 161, 171, 181, 196, 206]
STEP = {"lnear": 6, "lmid": 6, "lfar": 6}


def run(name, x):
    s = M.shot(x); s["steps"] = {k: s["steps"][k] for k in ("pieces", "fall")}
    for k in ("skins", "tear"): del s["steps"]["fall"][k]
    path = f"{W}/{name}.json"; json.dump(s, open(path, "w"))
    r = subprocess.run([*RUN, "fall", path, "--points", W + "/tracks.json", "--frames", ",".join(map(str, FRAMES)), "--out", f"{W}/{name}"], capture_output=True, text=True)
    os.remove(path); shutil.rmtree(f"{W}/{name}", ignore_errors=True)
    try: return json.loads(r.stdout[r.stdout.index("{"):])["points"]
    except (ValueError, KeyError): print(name, "failed", r.stderr[-300:], r.stdout[-300:]); return None


def cost(P):
    """Miss down, miss sideways (a little more dearly), when each point starts, and how the slopes between points differ."""
    if not P: return 999
    v, down = list(P.values()), lambda a, k: P[a]["down_ours"][k] - P[a]["down_film"][k] if P[a]["down_film"][k] is not None else None
    def slope(a, b):
        q = [abs(down(a, k) - down(b, k)) for k in range(12) if None not in (down(a, k), down(b, k))]
        return sum(q) / len(q)
    late = sum(abs(down(a, k)) for a in ("corner", "c2", "pentL", "pentR") for k in (12, 13))
    return sum(q["mean_miss_px"]["down"] + 1.2 * q["mean_miss_px"]["right"] + .4 * abs(q["starts"]["film"] - (q["starts"]["ours"] or 200)) for q in v) / len(v) + .03 * late + .4 * (1.5 * slope("pentR", "pentL") + slope("c5", "c3") + slope("c7", "c5") + 1.5 * slope("left", "corner"))


def change(x, R, s):
    y = json.loads(json.dumps(x))
    for k in y:
        if k == "cut":
            if R.random() < .7: y[k] = [min(max(c + (R.gauss(0, 6 * s) if R.random() < .35 else 0), 5), 118) for c in y[k]]
        elif isinstance(y[k], list):
            for i in range(len(y[k])):
                if R.random() < .25: y[k][i] *= math.exp(R.gauss(0, .6 * s))
            # Floors softer than this let the frame roll over like a paper bag.
            if k == "ssy": y[k][1] = max(y[k][1], .015)
            if k == "stiff": y[k] = [max(y[k][0], 1), max(y[k][1], .055)]      # weaker, and the storeys sway
            if k == "rear": y[k] = [min(v, 1) for v in y[k]]
        elif k == "feet": pass                              # more of them bend where one sees it
        elif k == "b6":
            if R.random() < .08: y[k] = 1 - y[k]
        elif k in ("hnear", "hmid", "hfar", "lo", "block"):
            if R.random() < .12: y[k] = min(max(y[k] + R.choice([-1, 1]), {"lo": 3, "block": 6}.get(k, 1)), {"lo": 5, "block": 10}.get(k, 6))
        elif k in ("tnear", "tmid", "tfar"):
            if R.random() < .12: y[k] = min(max(y[k] + R.choice([-1, 1]), 0), 3)
        elif k in STEP:
            if R.random() < .3: y[k] = min(max(y[k] + R.gauss(0, STEP[k] * s), -30), 40)
        elif R.random() < .25: y[k] *= math.exp(R.gauss(0, .4 * s))
    y["upper"] = max(y["upper"], .3)
    return y


if __name__ == "__main__":
    os.makedirs(W, exist_ok=True); N, R = int(sys.argv[1]), random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    shutil.copy(D + "/set.blend", W); T = json.load(open(D + "/tracks.json"))
    # The film loses sight of the roof at frame 186. It must go on down, or the building stands in the dust: at the speed it had.
    T["points"]["corner"]["film"] += [[196, 895, 672], [206, 900, 726]]; T["points"]["c2"]["film"] += [[196, 1046, 667], [206, 1046, 722]]
    T["points"]["pentL"]["film"] += [[196, 1000, 572], [206, 993, 622]]; T["points"]["pentR"]["film"] += [[196, 1046, 564], [206, 1026, 610]]
    json.dump(T, open(W + "/tracks.json", "w"))
    x = json.load(open(D + "/fall.json")); best = [(cost(run("start", x)), x)]; print("start", round(best[0][0], 1), flush=True)
    with cf.ThreadPoolExecutor(2) as pool:
        def one(k, y): return cost(run(f"t{k}", y)), y
        def next_one(k):
            a = best[min(int(R.expovariate(.8)), len(best) - 1)][1]
            if R.random() < .3: b = R.choice(best)[1]; a = {n: (a if R.random() < .6 else b)[n] for n in a}
            return pool.submit(one, k, change(a, R, R.choice([.15, .35, .7, 1.1])))
        k, going = 2, {next_one(0), next_one(1)}
        while going:
            for r in cf.wait(going, return_when=cf.FIRST_COMPLETED)[0]:
                going.discard(r); c, y = r.result()
                if c < best[0][0]: print(k, round(c, 1), flush=True); json.dump(y, open(D + "/fall.json", "w"), indent=1)
                best = sorted(best + [(c, y)], key=lambda b: b[0])[:8]
                if k < N: going.add(next_one(k)); k += 1

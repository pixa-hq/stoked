"""Writes frameblast.json from fall.json (found by tune_fall.py) and what is set below. Frames as in the film.
python3 make_shot.py [NAME]     a NAME that starts with "bare" leaves out the curtain's cloth, one that starts with "cloth" the dust"""
import json, os, sys
D = os.path.dirname(os.path.abspath(__file__))
BX, BY = 69 / 9, 9.4


def fall(x):
    """The rigid step. Column line 0 is the near corner, 9 the far end; row 0 is the long front, row 3 the rear. In `x`, by part (near 0-3, mid 4-6, far 7-9):
    cut: frame in which a line's columns go. h...: how many storeys of them. t...: storeys more at the rear row. l...: frames the rear row goes before the front.
    c...: how well columns stand up to crushing, as a share of `crush`; rear: the rear row's share of that, by part. foot...: joints of the lowest columns.
    feet: how many of the lowest joints (0-4, bottom up) are soft; 0, as they bend where one sees it. hold: joints between a column and the floor on its near side; stiff: the same for the near lines and those from `block` on,
    whose storeys sway if it is weak. fuse: on its far side, for lines from `lo` to below `block`: the floor of the bay beyond
    breaks off there when that bay goes, so the sag has a crease and does not drag the next bays along. bfuse: the same for all other lines.
    ssy, ssx, bssx: joints from floor to floor, across the building, along it in the crease, along it elsewhere.
    roof: joints of the long roof shed's lengths to each other and to the roof; panel: between the panels of one length; shed: between those of the roof house.
    b6: machine beds under one far bay, above .5 there."""
    part = lambda i: "near" if i < 4 else "mid" if i < 7 else "far"
    J = []
    for i in range(10):
        weak = x["lo"] <= i < x["block"]
        for n, a in ((i - 1, x["stiff"] if i < 4 or i >= x["block"] else x["hold"]), (i, x["fuse"] if weak else x["bfuse"])):
            if 0 <= n < 9: J += [{"between": [f"/Set/Column.{k:02}.{i}.*", f"/Set/Slab.{m:02}.{n}.*"], "times": a[0], "steel": a[1]} for k in range(10) for m in (k, k + 1) if m]
    for i in range(10):
        a = x["foot" + part(i)[0]]
        J += [{"between": [f"/Set/Column.{k:02}.{i}.*", f"/Set/Slab.{m:02}.{n}.*"], "times": a[0], "steel": a[1]} for k, m in ((0, 1), (1, 1), (1, 2), (2, 2))[:x["feet"]] for n in (i - 1, i) if 0 <= n < 9]
    J.append({"between": ["/Set/Slab*", "/Set/Slab*"], "times": x["ssy"][0], "steel": x["ssy"][1]})
    for i in range(1, 9):
        a = x["ssx"] if x["lo"] <= i < x["block"] else x["bssx"]
        J += [{"between": [f"/Set/Slab.{k:02}.{i}.*", f"/Set/Slab.{k:02}.{i - 1}.*"], "times": a[0], "steel": a[1]} for k in range(1, 11)]
    t, s = x["roof"]
    J += [{"between": ["/Set/Attic*", "/Set/Attic*"], "times": t, "steel": s}, {"between": ["/Set/House*", "/Set/House*"], "times": x["shed"][0], "steel": x["shed"][1]}, {"between": ["/Set/House*", "/Set/Attic*"], "times": .3, "steel": .02}, {"between": ["/Set/Attic*", "/Set/Slab*"], "times": t * 5, "steel": s * 5}]
    # The panels over one length of the long shed hold together; it parts between the lengths.
    for i in range(5):
        a = 4 * i                                            # front wall, rear wall, front half of the roof, rear half
        pairs = [(a, a + 2), (a + 1, a + 3), (a + 2, a + 3)] + ([(20, a), (20, a + 2), (22, a + 1), (22, a + 3)] if i == 0 else [(21, a), (21, a + 2), (23, a + 1), (23, a + 3)] if i == 4 else [])
        J += [{"between": [f"/Set/Attic.{m:02}*", f"/Set/Attic.{n:02}*"], "times": x["panel"][0], "steel": x["panel"][1]} for m, n in pairs]
    stronger = {"/Set/Column.00*": x["strong"], "/Set/Column.01*": x["strong"], "/Set/Slab.10*": x["upper"], "/Set/Slab.09*": x["upper"]}
    charges = []
    for i, f in enumerate(x["cut"]):
        for j in range(4):
            back = j / 3
            for k in range(2, 10): stronger[f"/Set/Column.{k:02}.{i}.{j}*"] = min(x["c" + part(i)] * x["rear"][("near", "mid", "far").index(part(i))] ** back, 1.0)
            top = x["h" + part(i)] + int(round(back * x["t" + part(i)]))
            charges.append({"frame": int(round(max(int(round(f)) - x["l" + part(i)] * j / 3, 3))), "min": [max(i * BX - 1, 0), max(j * BY - 1.5, 0), -.1], "max": [i * BX + 1, j * BY + 1.5, 3.9 + 4.02 * top],
                "of": [f"/Set/Column.{k:02}*" for k in range(top + 1)], "crush": True, "push": 3, "dust": .02})
            # Its gas goes off at the foot, behind the curtain.
            charges.append({"frame": charges[-1]["frame"], "min": charges[-1]["min"], "max": [i * BX + 1, j * BY + 1.5, 3.5], "of": [], "gas": 5, "lasts": .4})
    return {"do": "rigid", "pieces": "pieces", "on": ["/Set/Ground"] + (["/Set/Bed*"] if x["b6"] > .5 else []), "density": 1500, "strength": x["strength"], "shear": x["strength"] * 1.33, "press": 1.2e8, "toughness": .05,
        "stretch": x["stretch"], "spread": .3, "friction": .6, "steel": {"/Set/Slab*": .08, "/Set/Column*": .2, "/Set/Attic*": .05, "/Set/House*": .05},
        "crush": x["crush"], "stronger": stronger, "joints": J, "charges": charges}


def shot(x):
    f = fall(x)
    # The last charges stand in the open, on the slab: a flash no longer than a picture, then white smoke that leaks from the cut columns as they go down.
    for y, frame, gas, flash in ((28, 105, 5, 1.6), (18.8, 106, 7, 6), (0.4, 106, 7, 5)):
        where = {"frame": frame, "min": [-.6, y - .7, 8.1], "max": [.8, y + .7, 9.8], "of": []}
        f["charges"] += [{**where, "gas": flash, "lasts": .03}, {**where, "gas": gas, "lasts": 2.5}]
    # What still burns at two cuts a picture later.
    f["charges"] += [{"frame": 107, "min": [-.4, y - .4, 8.6], "max": [.4, y + .4, 9.4], "of": [], "gas": 1.3, "lasts": .03} for y in (18.8, 0.4)]
    f["skins"] = ["/Set/Bars", "/Set/Casings", "/Set/Beams", "/Set/Joists", "/Set/Fascia", "/Set/Rooms", "/Set/Shafts", "/Set/Pale*", "/Set/Rims", "/Set/Openings", "/Set/Masts"]
    f["tear"] = .4
    # The curtain hangs from the edge of the slab and goes down with it.
    holds = []
    for a, b, c in json.load(open(D + "/curtain_tops.json")):
        i, j = min(max(int(a / BX), 0), 8), min(max(int(b / BY), 0), 2)
        holds.append({"near": [a, b, c], "within": .02, "to": f"/Set/Slab.02.{i}.{j}*"})
    return {"scene": "set.blend", "look": {"exposure": 1.0, "video": True, "glare": .5, "haze": 0.0}, "steps": {
        "pieces": {"do": "fracture", "of": ["/Set/Slab*", "/Set/Column*", "/Set/Attic*", "/Set/House*"], "size": 8, "seed": 1, "whole": ["/Set/Column*", "/Set/House*", "/Set/Attic*"]},
        "fall": f,
        "curtain": {"do": "cloth", "of": {"/Set/Curtain": {"like": "canvas", "porous": .003}}, "on": ["/Set/Ground"], "hold": holds, "holds_gas": True},
        "dust": {"do": "gas", "program": "dust.metal"}}}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "frameblast"
    s = shot(json.load(open(D + "/fall.json")))
    if name.startswith("bare"): del s["steps"]["curtain"]
    if name.startswith("cloth"): del s["steps"]["dust"]
    json.dump(s, open(f"{D}/{name}.json", "w"), indent=1)

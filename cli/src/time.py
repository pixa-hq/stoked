"""time.py FOLDER: where every second of a command went. `stoked probe time` writes the folder and runs this.

FOLDER/trace.sqlite  what the card did and which driver calls were made (nsys)
FOLDER/samples.bin   where each thread was, every few ms of its own time on the processor (time_sampler.c)
FOLDER/runs.json     how long the command took without any instrument, and what else was on the card

Every nanosecond between the start and the end of the process goes into exactly one row, so the rows add up to the clock.
"""
import bisect, collections, json, os, re, sqlite3, statistics, struct, subprocess, sys

# The first stage that fits any function on the stack.
STAGES = [(name, re.compile(rule)) for name, rule in [
    ("start the card", r"MTLCreateSystemDefaultDevice"),
    ("compile kernels", r"stoked_nvidia::(compile|rewrite)|newLibraryWith|newComputePipeline|newFunction"),
    ("write pictures", r"write_png|take::encode|stoked_render::develop"),
    ("draw", r"stoked_render::"),
    ("read the scene", r"scene::Scene|serde_json|load_scene|bake|blender"),
    ("cloth", r"stoked_(sim|rigs)::(soft|cloth)|stoked_rigs::flow"),
    ("grains", r"stoked_(sim|rigs)::grains"),
    ("water", r"stoked_(sim|rigs)::water"),
    ("rigid", r"stoked_sim::(rigid|blows|layers|stress|joints)"),
    ("gas", r"stoked_(sim|rigs)::(gas|program|detail|pour|billows)"),
    ("pieces, skins, debris", r"stoked_rigs::(breaks|skins|pieces)|stoked_sim::solid|Fracture|voronoi"),
    ("between the steps", r"stoked_rigs::steps"),
    ("command", r"stoked::|stoked_core"),
]]
WORKS, COPIES = "card works", "card copies"
IDLE = "card idle: "
PROCESSOR, OTHERS, PAGES = IDLE + "processor works", IDLE + "waits for other threads", IDLE + "shared memory moves page by page"
LAUNCH, WAIT, NOBODY = IDLE + "launch calls", IDLE + "waits for the card", IDLE + "nobody works (a disk, another program or a lock)"
COPY_KINDS = {1: "up", 2: "down", 3: "to texture", 4: "from texture", 7: "card to texture", 8: "on the card", 11: "pages up", 12: "pages down"}
OURS = re.compile(r"^<?stoked\w*::")
MS = 1e6
FEW, LONG = 4096, 10e3  # a launch of fewer threads that lasts longer than this (ns) hardly uses the card


def kind_of_call(name):
    name = name.split("_v")[0]
    if name.startswith(("cuLaunch", "optixLaunch")): return LAUNCH
    if "Synchronize" in name or "Wait" in name: return WAIT
    if "Module" in name or "Link" in name: return IDLE + "loads compiled kernels"
    if name.startswith(("cuMemAlloc", "cuMemFree", "cuArray", "cuMipmapped", "cuTex", "cuSurf")): return IDLE + "makes and frees memory"
    if name.startswith(("cuMemcpy", "cuMemset")): return IDLE + "copy calls"
    return IDLE + "other driver calls"


def short(name):
    """`<a::B<C> as D>::e::{{closure}}` -> `a::B::e`"""
    name = re.sub(r"::\{\{closure\}\}|::\{closure[^}]*\}", "", name)
    while name.startswith("<"):
        depth = end = 0
        for end, c in enumerate(name):
            depth += (c == "<") - (c == ">" and name[end - 1] != "-")
            if depth == 0: break
        name = name[1:end].split(" as ")[0] + name[end + 1:]
    while re.search(r"<[^<>]*>", name): name = re.sub(r"(::)?<[^<>]*>", "", name)
    return name[:70]


def symbols(addresses, maps):
    """address -> [(function, place in the source)], innermost first. A library gives only its name."""
    parts, base = [], {}
    for line in open(maps):
        q = line.split(None, 5)
        if len(q) == 6 and q[5].startswith("/"):
            low, high = (int(x, 16) for x in q[0].split("-"))
            file = q[5].strip(); parts.append((low, high, file)); base[file] = min(base.get(file, 1 << 63), low - int(q[2], 16))
    starts, out, ask = [p[0] for p in parts], {}, collections.defaultdict(list)
    program = os.path.realpath(json.load(open(D + "runs.json"))["program"])
    for a in addresses:
        i = bisect.bisect_right(starts, a) - 1
        if i < 0 or a >= parts[i][1]: out[a] = [("?", "")]
        elif parts[i][2] == program: ask[program].append(a)
        else: out[a] = [("[" + os.path.basename(parts[i][2]) + "]", "")]
    for file, list_ in ask.items():
        said = subprocess.run(["addr2line", "-a", "-f", "-i", "-C", "-e", file], input="\n".join(hex(a - base[file] - 1) for a in list_), capture_output=True, text=True).stdout.split("\n")
        at, name, frames = -1, None, []
        for line in said:
            if re.fullmatch(r"0x[0-9a-f]+", line): at += 1; name = None; frames = out[list_[at]] = []
            elif at >= 0 and line and name is None: name = re.sub(r"::h[0-9a-f]{16}$", "", line)
            elif at >= 0 and line:
                m = None if "/library/" in line else re.search(r"/((?:core|sim|render|io|rigs|measure|cli|nvidia)/src/[\w/]+\.rs:\d+)", line)
                frames.append((name, m[1] if m else "")); name = None
    return out


def label(stack):
    """(stage or None, function, place) of a stack: the innermost function of ours that is not the layer that stands in for Metal."""
    names = [f for f in stack if "sampler.so" not in f[0]]
    stage = next((s for s, rule in STAGES if any(rule.search(n) for n, _ in names)), None)
    ours = [f for f in names if OURS.match(f[0])]
    upper = [f for f in ours if not f[0].lstrip("<").startswith("stoked_nvidia")]
    if upper or ours:
        name, place = (upper or ours)[0]
        layer = short(ours[0][0]).split("::")[-1] if upper and ours[0] is not upper[0] else ""
        library = names[0][0] if names[0][0].startswith("[") else ""
        return stage, short(name) + (" > " if layer or library else "") + " ".join(x for x in (layer, library) if x), place
    for n, place in names:  # left as the compiler wrote it: _RNCNvCs..13stoked_render9draw_bits..
        m = re.search(r"\d(stoked_[a-z]+)(\d+)(\w+)", n)
        if m: return stage, m[1] + "::" + m[3][:int(m[2])], place
    return stage, names[-1][0] if names else "?", ""


class Trace:
    def __init__(self):
        db = sqlite3.connect(D + "trace.sqlite"); ask = lambda s: db.execute(s).fetchall()
        tables = {x[0] for x in ask("select name from sqlite_master where type='table'")}
        text = dict(ask("select id, value from StringIds")); zero = ask("select utcEpochNs from TARGET_INFO_SESSION_START_TIME")[0][0]
        self.card = []  # (start, end, call, what, kernel or way, bytes or threads)
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables: self.card += [(a, b, c, WORKS, text[n].replace("mk_run_", ""), w) for a, b, c, n, w in ask("select start, end, correlationId, shortName, gridX * gridY * gridZ * blockX * blockY * blockZ from CUPTI_ACTIVITY_KIND_KERNEL")]
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables: self.card += [(a, b, c, COPIES, COPY_KINDS.get(k, f"kind {k}"), n) for a, b, c, k, n in ask("select start, end, correlationId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY")]
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables: self.card += [(a, b, c, COPIES, "fills", n) for a, b, c, n in ask("select start, end, correlationId, bytes from CUPTI_ACTIVITY_KIND_MEMSET")]
        if not self.card: sys.exit("NOTHING RAN on the card: the results came from the store, or the command failed.")
        self.card.sort(); self.caller, self.calls = {}, collections.defaultdict(list)
        for a, b, tid, name, c in sorted(ask("select start, end, globalTid, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")):
            self.caller[c] = tid & 0xffffff; self.calls[tid & 0xffffff].append((a, b, kind_of_call(text[name])))
        self.call_starts = {t: [x[0] for x in v] for t, v in self.calls.items()}
        # nsys can lose most of a trace. Calls and their kernels then go together, so that neither shows it: only its own note does. Beside that, launches whose kernel is not there.
        # OptiX launches are left out: their kernels go by another name.
        asked = [c for name, c in ask("select nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME") if text[name].startswith("cuLaunchKernel")]; ran = {x[2] for x in self.card if x[3] == WORKS}
        self.asked, self.ran = len(asked), sum(c in ran for c in asked)
        self.cut = "DIAGNOSTIC_EVENT" in tables and any("Not all CUDA events" in str(x[0]) for x in ask("select text from DIAGNOSTIC_EVENT"))

        with open(D + "samples.bin", "rb") as f:
            count, self.pid, born, died = map(int, f.readline().split()); raw = f.read()
        self.born, self.died = born - zero, died - zero
        found = sorted((x[0] - zero, x[1], x[3:3 + x[2]]) for x in struct.iter_unpack("<QII48Q", raw[:len(raw) // 400 * 400]) if x[0])
        self.times, self.threads = [x[0] for x in found], [x[1] for x in found]
        names = symbols({a for x in found for a in x[2]}, D + "samples.bin.maps"); known = {}
        self.labels = []
        for _, _, stack in found:
            if stack not in known: known[stack] = label([f for a in stack for f in names[a]])
            self.labels.append(known[stack])
        self.of_thread = collections.defaultdict(list)
        for i, t in enumerate(self.threads): self.of_thread[t].append(i)
        steps = [self.times[b] - self.times[a] for v in self.of_thread.values() for a, b in zip(v, v[1:])]
        self.period = min(max(statistics.median(steps) if steps else 4 * MS, MS), 10 * MS)
        self.staged = {t: [i for i in v if self.labels[i][0]] for t, v in self.of_thread.items()}
        self.staged_times = {t: [self.times[i] for i in v] for t, v in self.staged.items()}

    def near(self, thread, at):
        """What the thread was in at this time, by its nearest sample."""
        v = self.staged_times.get(thread)
        if not v: return None
        i = bisect.bisect(v, at); best = min((j for j in (i - 1, i) if 0 <= j < len(v)), key=lambda j: abs(v[j] - at))
        return self.labels[self.staged[thread][best]] if abs(v[best] - at) < 20 * MS else None


def account(t):
    """Hand every nanosecond to a row (stage, what, function)."""
    rows, places = collections.Counter(), collections.defaultdict(collections.Counter)
    core_time, core_span = collections.Counter(), collections.Counter()
    kernels, copies, pages = collections.defaultdict(lambda: [0, 0, [], 0]), collections.defaultdict(lambda: [0, 0, 0]), collections.defaultdict(lambda: [0, 0, 0])
    moved = [0, 0]; kernel = "start"
    stage = "start"
    # One gap: the card idle between two kernels. What the processor did meanwhile, and the bytes that went down and up.
    new = lambda: {"idle": 0, "does": collections.Counter(), "up": 0, "down": 0}
    gap, last, gaps = new(), None, collections.defaultdict(lambda: {"ms": [], "does": collections.Counter(), "up": 0, "down": 0, "came_up": 0})

    def close(before, after):
        g = gaps[(stage, before, after)]; g["ms"].append(gap["idle"] / MS); g["does"].update(gap["does"])
        for way in ("up", "down"): g[way] += gap[way]
        g["came_up"] += gap["up"] > 0
        return g, gap["up"] > 0

    def add(span, l, what, other="too short for a sample"):
        key = (l and l[0]) or stage, what, l[1] if l else other
        rows[key] += span
        if l and l[2]: places[key][l[2]] += span
        if what.startswith(IDLE): gap["idle"] += span; gap["does"][(what[len(IDLE):], key[2])] += span
        return key

    def idle(a, b, thread, between):
        """The card has nothing to do from a to b; `thread` gives it the next work."""
        calls, i, own, parts = t.calls.get(thread, []), max(0, bisect.bisect(t.call_starts.get(thread, []), a) - 1), a, []
        while i < len(calls) and calls[i][0] < b:
            x, y, what = calls[i]; i += 1; x, y = max(x, own), min(y, b)
            if y <= x: continue
            if x > own: parts.append((own, x, None))
            parts.append((x, y, what)); own = y
        if own < b: parts.append((own, b, None))
        for x, y, what in parts:
            span = y - x
            if what: add(span, t.near(thread, x), what); continue
            inside = range(bisect.bisect_left(t.times, x), bisect.bisect_left(t.times, y)); mine = [m for m in inside if t.threads[m] == thread]
            if span < 2 * t.period and between.count("pages") == 2: add(span, t.near(thread, (x + y) / 2), PAGES); continue
            if span < 2 * t.period and not mine: add(span, t.near(thread, (x + y) / 2), PROCESSOR, between); continue
            # The thread itself was at work where its samples fill the stretch; else it waited for others.
            busy = len(mine) * t.period > 0.4 * span; pick = mine if busy else inside
            if not pick: add(span, None, NOBODY, ""); continue
            for m in pick:
                key = add(span / len(pick), t.labels[m], PROCESSOR if busy else OTHERS)
                core_time[key] += len(inside) * t.period / max(span, t.period) * span / len(pick); core_span[key] += span / len(pick)

    votes = collections.defaultdict(collections.Counter)
    for a, _, call, what, name, _ in t.card:
        l = t.near(t.caller.get(call), a)
        if what == WORKS and l: votes[name][l[0]] += 1
    usual = {n: v.most_common(1)[0][0] for n, v in votes.items()}
    end, before = t.born, "start"
    for a, b, call, what, name, size in t.card:
        thread = t.caller.get(call, t.pid)
        if a > end: idle(end, a, thread, f"between {before} and {name}")
        l = t.near(t.caller.get(call), a); stage = (l and l[0]) or usual.get(name) or stage; before = name
        if b > max(a, end): rows[(stage, what, "")] += b - max(a, end)
        if what == WORKS: k = kernels[(stage, name)]; k[0] += b - a; k[1] += 1; k[2].append(size); k[3] += (b - a) if 0 < size < FEW and b - a > LONG else 0
        else: k = copies[(stage, name)]; k[0] += b - a; k[1] += 1; k[2] += size
        if what == WORKS:
            last, came = close(kernel, name); running, gap = b, new()
        else:
            way = "up" if name in ("up", "to texture", "pages up") else "down" if name in ("down", "from texture", "pages down") else None
            if way == "up" and last and a < running:  # the kernel asked for this page itself: it belongs to the gap before it
                last["up"] += size; last["came_up"] += not came; came = True
            elif way: gap[way] += size
        if what == WORKS:
            if moved[0]: p = pages[(kernel, name)]; p[0] += moved[0]; p[1] += moved[1]; p[2] += 1
            kernel, moved = name, [0, 0]
        elif name.startswith("pages"): moved[0] += size; moved[1] += 1
        end = max(end, b)
    stage = "write pictures"; idle(end, t.died, t.pid, "after the last work"); close(kernel, "the end")
    return rows, places, {k: core_time[k] / core_span[k] for k in core_time}, kernels, copies, pages, gaps


def main():
    t = Trace(); rows, places, cores, kernels, copies, pages, gaps = account(t); runs = json.load(open(D + "runs.json"))
    whole = t.died - t.born; total = sum(rows.values()); of = lambda what: sum(v for k, v in rows.items() if k[1] == what)
    lost = sum(1 for l in t.labels if not l[1].startswith("stoked"))
    out = {**runs, "traced_ms": round(whole / MS, 1), "launches_asked": t.asked, "launches_recorded": t.ran, "trace_cut_short": t.cut, "not_explained_ms": round((whole - total) / MS, 3), "card_works_ms": round(of(WORKS) / MS, 1), "card_copies_ms": round(of(COPIES) / MS, 1),
           "samples": len(t.labels), "samples_outside_our_code": lost, "ms_a_sample": round(t.period / MS, 2),
           "rows": [{"stage": s, "what": w, "function": f, "ms": round(v / MS, 3), "share": round(v / whole, 5), **({"place": places[k].most_common(1)[0][0]} if places.get(k) else {}), **({"cores": round(cores[k], 1)} if k in cores else {})} for k, v in rows.most_common() for s, w, f in [k]],
           "kernels": [{"stage": s, "kernel": n, "ms": round(v[0] / MS, 3), "launches": v[1], "us_a_launch": round(v[0] / v[1] / 1e3, 2), "threads_middle": int(statistics.median(v[2])), "few_threads_ms": round(v[3] / MS, 3), "why_not_faster": "reason not measured"} for (s, n), v in sorted(kernels.items(), key=lambda x: -x[1][0])],
           "copies": [{"stage": s, "way": n, "ms": round(v[0] / MS, 3), "times": v[1], "MB": round(v[2] / 1e6, 1)} for (s, n), v in sorted(copies.items(), key=lambda x: -x[1][0])],
           "pages": [{"after": a, "before": b, "MB": round(v[0] / 1e6, 1), "moves": v[1], "times": v[2]} for (a, b), v in sorted(pages.items(), key=lambda x: -x[1][0])],
           "gaps": [{"stage": s, "after": a, "before": b, "idle_ms": round(sum(v["ms"]), 3), "times": len(v["ms"]), "longest_ms": round(max(v["ms"]), 3), "MB_down": round(v["down"] / 1e6, 2), "MB_up": round(v["up"] / 1e6, 2), "times_up": v["came_up"],
                     "processor": [{"what": w, "function": f, "ms": round(n / MS, 3)} for (w, f), n in v["does"].most_common(6)]} for (s, a, b), v in sorted(gaps.items(), key=lambda x: -sum(x[1]["ms"]))]}
    with open(D + "time.json", "w") as f: json.dump(out, f, indent=1)

    pc = lambda ns: f"{100 * ns / whole:4.1f} %"
    print(f"TIME {whole / 1e9:.2f} s traced, {runs['plain_ms'] / 1e3:.2f} s without instruments" + (f", {runs['first_ms'] / 1e3:.2f} s on a first start, with no kernel compiled yet" if runs.get("first_ms") else ""))
    if runs["others"]: print(f"CARE the card was NOT empty ({runs['others']} other programs): these figures are no measurement. Run it again alone.")
    if t.cut: print("CARE the trace is cut short: nsys says that it may not hold all that the card did. Times by kernel, launches and idle time are wrong. Run it again.")
    elif t.ran < t.asked: print(f"CARE the trace lost {t.asked - t.ran} of {t.asked} launches: times by kernel and idle time are wrong. Run it again.")
    if runs["plain_ms"] > 1.5 * whole / MS and not runs.get("first_ms"): print("CARE the run without instruments was much slower: it probably compiled kernels first. Run it again.")
    if lost > len(t.labels) / 3: print(f"CARE {100 * lost // len(t.labels)} % of the samples show no function of ours; build with RUSTFLAGS='-C force-frame-pointers=yes' for better names.")
    print(f"card works {pc(of(WORKS))}, copies {pc(of(COPIES))}, idle {pc(whole - of(WORKS) - of(COPIES))}. If the card were never idle: {(of(WORKS) + of(COPIES)) / 1e9:.2f} s. Not explained: {(whole - total) / MS:.1f} ms")
    print(f"\nSTAGES, seconds\n  {'':<22}{'all':>7}{'works':>8}{'copies':>8} | card idle:{'processor':>10}{'others':>8}{'pages':>8}{'launch':>8}{'wait':>8}{'rest':>8}")
    stages = collections.defaultdict(collections.Counter)
    for (s, w, _), v in rows.items(): stages[s][w] += v
    for s, c in sorted(stages.items(), key=lambda x: -sum(x[1].values())):
        a = [c[k] for k in (WORKS, COPIES, PROCESSOR, OTHERS, PAGES, LAUNCH, WAIT)]; n = sum(c.values()); a.append(n - sum(a)); f = [f"{x / 1e9:8.2f}" for x in a]
        print(f"  {s:<22}{n / 1e9:7.2f}{f[0]}{f[1]} |           {f[2]:>10}{''.join(f[3:])}")
    print("\nLOST, the card idle, largest first")
    for r in [r for r in out["rows"] if r["what"].startswith(IDLE)][:12]:
        print(f"  {r['ms']:7.0f} ms {100 * r['share']:4.1f} %  {r['stage']}: {r['what'][len(IDLE):]}, {r['function']}" + (f", {r['cores']} cores" if "cores" in r else "") + (f", {r['place']}" if "place" in r else ""))
    print("\nGAPS, the card idle between two kernels: what the processor did, and what went down before and up after")
    for g in out["gaps"][:12]:
        up = f"{g['MB_up']:.1f} MB up" + (f" in {g['times_up']} of them" if g["times_up"] < g["times"] else "") if g["times_up"] else "nothing goes up"
        print(f"  {g['idle_ms']:7.0f} ms {100 * g['idle_ms'] * MS / whole:4.1f} %  {g['stage']}: after {g['after']}, before {g['before']}, {g['times']} x, longest {g['longest_ms']:.1f} ms; {g['MB_down']:.1f} MB down, {up}")
        for d in g["processor"][:3]:
            if d["ms"] > 0.05 * g["idle_ms"]: print(f"          {d['ms']:7.0f} ms  {d['what']}, {d['function'][:90]}")
    print("\nKERNELS (why each is not faster: reason not measured)")
    for k in out["kernels"][:12]: print(f"  {k['ms']:7.0f} ms {k['ms'] * MS / whole * 100:4.1f} %  {k['stage']}: {k['kernel']}, {k['launches']} x {k['us_a_launch']} us, {k['threads_middle']} threads" + (f". FEW THREADS for {k['few_threads_ms']:.0f} ms: does one thread walk a long list?" if k["few_threads_ms"] > 0.005 * whole / MS else ""))
    print("\nCOPIES")
    for c in out["copies"][:6]: print(f"  {c['ms']:7.0f} ms  {c['stage']}: {c['way']}, {c['MB']:.0f} MB in {c['times']}")
    if out["pages"]: print("\nPAGES of shared memory that moved, between which kernels")
    for p in out["pages"][:5]: print(f"  {p['MB']:7.0f} MB in {p['moves']} moves, {p['times']} times, after {p['after']}, before {p['before']}")
    print(f"\nNOT CHECKED work that need not be done (`stoked probe launches` shows loops at their limit).\nDONE all rows: {D}time.json")


D = os.path.join(sys.argv[1], "")
main()

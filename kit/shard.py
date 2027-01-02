"""shard.py TREE LAUNCHES_DIR SHARD SHARDS OUT: plans one part of the launches with the launch plan harness of TREE."""
import atexit, glob, gzip, json, os, re, shutil, signal, sys, tempfile, time, urllib.request

tree, src, shard, shards, out = sys.argv[1:6]
tree, src, out, shard, shards = os.path.abspath(tree), os.path.abspath(src), os.path.abspath(out), int(shard), int(shards)
if os.environ.get("SHARD_CLEAN") != "1":  # the runner's own variables must not reach the planner
    keep = {k: os.environ[k] for k in ("PATH", "LANG", "LD_LIBRARY_PATH", "pythonLocation", "LANES", "TMPDIR") if k in os.environ}
    keep.update(HOME = os.environ["HOME"], SHARD_CLEAN = "1", CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2", **json.load(open(src + "/env.json")))
    os.execve(sys.executable, [sys.executable, *sys.argv], keep)
del os.environ["SHARD_CLEAN"]
lanes = int(os.environ.pop("LANES", 0) or 2 * (os.cpu_count() or 2))
def _host():  # what the planner could read of this runner itself
    def rd(f, n = 200):
        try:
            return open(f, errors = "replace").read(n).strip().replace("\n", " ")
        except OSError as e:
            return type(e).__name__
    info = open("/proc/cpuinfo", errors = "replace").read()
    pick = lambda k: next((x.split(":", 1)[1].strip() for x in info.splitlines() if x.startswith(k)), "?")
    v = {"cpu": pick("model name"), "flags": "amx_tile" in pick("flags"), "avx512": "avx512f" in pick("flags"), "n": os.cpu_count(), "allowed": len(os.sched_getaffinity(0)), "mem": rd("/proc/meminfo", 60), "kernel": rd("/proc/version", 90), "cgroup": rd("/proc/self/cgroup"), "cpu.max": rd("/sys/fs/cgroup/cpu.max"), "drm": [(d, rd(f"/sys/class/drm/{d}/device/vendor", 20)) for d in (sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else [])][:4], "disk": shutil.disk_usage("/").free >> 30, "dmi": rd("/sys/class/dmi/id/sys_vendor", 40), "load": os.getloadavg()}
    print("HOST", json.dumps(v), flush = True)
_host()
tests = tree + "/studio/backend/tests"
sys.path[:0] = [tests, tree + "/studio/backend"]
os.chdir(tree + "/studio/backend")
def _tmpdir(prefix):
    """A folder of this run: in the workspace on our host (never /tmp), gone at the end, also after an error or a kill."""
    here = re.match(r"(.*/workspace_[^/]+)/", tree)
    base = os.environ.get("TMPDIR") or (here and here.group(1) + "/temp") or None
    tempfile._RandomNameSequence.characters = "acdefhjnopqrsuvwxyz"  # Studio reads a model's size from its whole path: a folder s_ab_7b_x made a 2B model a 7B one (2027-01-02)
    d = os.path.realpath(tempfile.mkdtemp(prefix = prefix, dir = base))
    me = os.getpid()
    atexit.register(lambda: os.getpid() == me and shutil.rmtree(d, ignore_errors = True))  # not in a forked child
    return d


signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that atexit runs
t0 = time.time()
need = os.path.join(src, "headers.json")  # {file: [url, bytes, size]} or {file: "@other file"}
if os.path.exists(need):
    links, hdr = {}, _tmpdir(prefix = "s_hdr_")
    for i, (rel, s) in enumerate(json.load(open(need)).items()):
        if isinstance(s, str):
            links[rel] = s
            continue
        links[rel] = p = f"{hdr}/{i}_{os.path.basename(rel)}"
        for k in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(s[0], headers = {"Range": f"bytes=0-{s[1] - 1}"}), timeout = 120) as r, open(p, "wb") as f:
                    f.write(r.read(s[1]))
                assert os.path.getsize(p) == min(s[1], s[2])
                break
            except Exception as e:
                print("again", rel, e)
                time.sleep(5 * k + 5)
        else:
            sys.exit(f"no header for {rel}")
        os.truncate(p, s[2])
    json.dump(links, open(tests + "/fixtures/launch_plan/u8links.json", "w"))
import _launch_plan_harness as H
import core.inference.llama_cpp as lc

assert lc.__file__.startswith(tree), lc.__file__
parts = sorted(p for p in glob.glob(src + "/*.json") if os.path.basename(p) not in ("env.json", "headers.json"))
every, runs, names, profiles, at = [], [], [], {}, 0
BLOCK = 20
for p in parts:
    q, k = json.load(open(p)), len(names)
    own, cells = q["profiles"], []
    for c in q["cells"]:
        if at // BLOCK % shards == shard:
            n = dict(c)
            if c["profile"] in own:  # parts use the same profile names
                n["profile"] = f"z{k}z{c['profile']}"
                n["id"] = "|".join([*c["id"].split("|")[:-1], n["profile"]])
                profiles[n["profile"]] = own[c["profile"]]
            cells.append((n, c["id"]))
        at += 1
    if cells:
        names.append((os.path.basename(p)[:-5], {n["id"]: i for n, i in cells}))
        runs.append(([n for n, _ in cells], q["env"], q["harness_env"]))
work = _tmpdir(prefix = "s_")
fx = tests + "/fixtures/launch_plan/"
known, more = json.load(open(fx + "manifest.json")), {}
for m in H._headers().getmembers():  # main got a header that the older file list of this kit does not know: it is unpacked and taken away again
    if m.name not in known["files"]:
        known["files"][m.name] = more[m.name] = {"size": m.size}
if more:
    json.dump(known, open(fx + "manifest.json", "w"))
H.materialize(work + "/models")
for rel in more:
    os.remove(work + "/models/" + rel)
    print("not used:", rel)
print(f"{sum(len(r[0]) for r in runs)} launches of {at} in {len(runs)} parts, ready after {time.time() - t0:.0f} s", flush = True)
if os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") < 20 << 30: lanes = min(lanes, 4 if len(names) > 20 else 5)  # 8 planners filled the 16 GB of the free machines: they stop or hang (2027-01-02: 22 of 24 with all models at once)
print("planners", lanes, flush = True)
rows = H.run_plans(runs, work + "/models", work, lanes, profiles, timeout = 3000)
os.makedirs(out, exist_ok = True)
died = 0
for i, ((name, back), got) in enumerate(zip(names, rows)):
    res = {}
    for z, c in back.items():
        r = dict(got[z], id = c)
        died += "child died" in str(r.get("error"))
        if isinstance(r.get("rf"), dict):  # the starts are all that is compared; logs and state are large
            full = r["rf"].get("log") if profiles.get(z.split("|")[-1], {}).get("keeplog") and ("draft-mtp" not in str(r["rf"].get("starts")) or len(res) < 2) else None
            r = {**{q: r.get(q) for q in ("id", "error", "warning")}, "rf": {"starts": r["rf"].get("starts")}}
            if full:
                r["log"] = full
        else:
            r = {q: r.get(q) for q in ("id", "argv", "env_added", "error", "warning", "retry_argv", "retry_env_added")}
        res[c] = r
    text = json.dumps(res).replace(work, "@@W@@")
    if len(runs) > 1:
        text = text.replace(f"@@W@@/{i}.", "@@W@@/")
    with gzip.open(f"{out}/{name}.{shard}.json.gz", "wt") as f:
        f.write(text)
extra = sorted(glob.glob(work + "/**/*.mkplan", recursive = True))  # what the harness noted beside a launch
if extra:
    open(f"{out}/mkplan.{shard}.jsonl", "w").write("".join(open(p).read() for p in extra))
rowsall = [r for got in rows for r in got.values()]
none = [r for r in rowsall if not r.get("argv") and not ((r.get("rf") or {}).get("starts"))]
odd = [r for r in none if any(w in str(r.get("error")) for w in ("FileNotFoundError", "ModuleNotFoundError", "ImportError", "child died", "PermissionError"))]
why = {}
for r in none:
    w = "".join(x for x in str(r.get("error"))[:160] if not x.isdigit())
    why[w] = why.get(w, 0) + 1
print("without a launch", len(none), "of", len(rowsall), sorted(why.items(), key = lambda x: -x[1])[:6])
# a card that the installed build has no code for is refused by Studio itself: no fault of the setup
none = [r for r in none if "only has GPU code for" not in str(r.get("error"))]
if len(odd) > 2 or len(none) > max(5, 0.15 * len(rowsall)):
    sys.exit(f"VOID: {len(none)} launches without a command line, {len(odd)} of them with an error of the setup")
print(f"done after {time.time() - t0:.0f} s, died {died}")

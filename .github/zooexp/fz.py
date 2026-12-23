"""Run each zoo test file in its own forked process, from a parent that never imported unsloth or unsloth_zoo.
fz.py OUTDIR k/n   (cwd = zoo checkout). Pass 1: conftest without `import unsloth`, under strace.
fz.py OUTDIR k/n --files list.txt --normal : unmodified conftest."""
import json, os, re, signal, sys, time, zlib, glob, xml.etree.ElementTree as ET
sys.path.insert(0, os.getcwd())
out, shard = sys.argv[1], sys.argv[2]; normal = "--normal" in sys.argv; tag = "N" if normal else "T"
os.makedirs(out, exist_ok=True); k, n = map(int, shard.split("/")); J = int(os.environ.get("FZ_JOBS", "4"))
if "--files" in sys.argv: files = open(sys.argv[sys.argv.index("--files") + 1]).read().split()
else:
    files = sorted(glob.glob("tests/**/test_*.py", recursive=True))
    files = [f for f in files if zlib.crc32(f.encode()) % n + 1 == k]
import torch, numpy, transformers, datasets, peft, accelerate, pytest, _pytest.assertion.rewrite  # noqa
import transformers.modeling_utils, transformers.trainer  # noqa
for m in ("trl", "bitsandbytes", "triton", "safetensors.torch", "xdist", "pytest_timeout"):
    try: __import__(m)
    except Exception as e: print("preimport", m, repr(e))
bad = [m for m in sys.modules if m.split(".")[0] in ("unsloth", "unsloth_zoo")]
assert not bad, bad
def child(f, slug):
    os.setsid(); fd = os.open(f"{out}/{slug}.{tag}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC); os.dup2(fd, 1); os.dup2(fd, 2)
    if not normal: os.environ["FZ_NO_UNSLOTH"] = "1"
    rc = 99
    try:
        try: os.stat(f"/ZTMARK/{f}")
        except OSError: pass
        rc = int(pytest.main(["-q", "-rs", "--tb=short", "-p", "no:cacheprovider", "-p", "no:randomly", f"--junitxml={out}/{slug}.{tag}.xml", f]))
        m = sorted(x for x in sys.modules if x.split(".")[0] == "unsloth"); open(f"{out}/{slug}.{tag}.mods", "w").write("\n".join(m))
    except BaseException as e:
        import traceback; traceback.print_exc()
    finally:
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
live, res, q, t0 = {}, {}, list(files), time.time()
while q or live:
    while q and len(live) < J:
        f = q.pop(0); slug = f.replace("/", "__")[:-3]; pid = os.fork()
        if pid == 0: child(f, slug)
        live[pid] = (f, slug, time.time())
    pid, st = os.waitpid(-1, os.WNOHANG)
    if pid == 0:
        for p, (f, s, t) in list(live.items()):
            if time.time() - t > 900:
                try: os.killpg(p, signal.SIGKILL)
                except OSError: pass
        time.sleep(0.05); continue
    if pid not in live: continue
    f, slug, t = live.pop(pid); r = dict(rc=os.waitstatus_to_exitcode(st), s=round(time.time() - t, 1), tests={})
    try:
        for c in ET.parse(f"{out}/{slug}.{tag}.xml").iter("testcase"):
            kind = "pass"; msg = ""
            for x in c:
                if x.tag in ("failure", "error", "skipped"): kind = x.tag; msg = (x.get("message") or "")[:200]
            r["tests"][f"{c.get('classname')}::{c.get('name')}"] = [kind, msg]
    except Exception as e: r["xml"] = repr(e)
    res[f] = r
    if len(res) % 25 == 0: print(f"{len(res)}/{len(files)} {time.time()-t0:.0f}s", flush=True)
json.dump(res, open(f"{out}/res.{tag}.json", "w"))
redo = [f for f, r in res.items() if r["rc"] != 0 or any(v[0] != "pass" for v in r["tests"].values())]
if not normal: open(f"{out}/redo.txt", "w").write("\n".join(redo))
print("done", len(res), "redo", len(redo), f"{time.time()-t0:.0f}s")

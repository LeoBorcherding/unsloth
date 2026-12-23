"""attrib.py trace.txt WS OUT.json: file events under WS (or unsloth dist metadata) -> test file via process tree."""
import re, sys, json, collections
parent, mark, ev = {}, {}, collections.defaultdict(collections.Counter); ws = sys.argv[2].rstrip("/")
C1 = re.compile(r"^(\d+) +(?:clone3?|v?fork)\(.*= (\d+)$"); C2 = re.compile(r"^(\d+) +<\.\.\. (?:clone3?|v?fork) resumed>.*= (\d+)$")
M = re.compile(r"/ZTMARK/(\S+?)\""); P = re.compile(r'(?:AT_FDCWD<([^>]*)>|\d+<([^>]*)>)?(?:, )?"((?:[^"\\]|\\.)*)"')
import os.path
for l in open(sys.argv[1], errors="replace"):
    l = l.rstrip("\n"); m = C1.match(l) or C2.match(l)
    if m: parent[m[2]] = m[1]; continue
    pid = l.split(" ", 1)[0]; m = M.search(l)
    if m: mark[pid] = m[1]; continue
    call = l[len(pid):].strip().split("(")[0]; hit = " = -1 " not in l and "unfinished" not in l
    for a, b, p in P.findall(l):
        q = p if p.startswith("/") else os.path.normpath((a or b or "") + "/" + p) if (a or b) else p
        q = os.path.normpath(q)
        if q == ws or q.startswith(ws + "/"): ev[pid][("" if hit else "!") + call + " " + (q[len(ws):] or "/")] += 1
        elif re.search(r"/(__editable__[^/]*unsloth[-_.\d]|unsloth-[\d.]+[^/]*\.(dist|egg)-info)", q) and "zoo" not in q: ev[pid][("" if hit else "!") + call + " META:" + q.split("site-packages/")[-1]] += 1
def owner(p):
    s = set()
    while p and p not in s:
        if p in mark: return mark[p]
        s.add(p); p = parent.get(p)
    return "?"
R = collections.defaultdict(collections.Counter)
for p, c in ev.items(): R[owner(p)].update(c)
json.dump({k: dict(v) for k, v in R.items()}, open(sys.argv[3], "w")); print("files with events", len(R), "marks", len(mark), "unowned", sum(R.get("?", {}).values()))

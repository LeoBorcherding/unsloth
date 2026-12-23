import json, os, torch
L = lambda t: torch.load(f"g/{t}.json.grad.pt"); R = lambda t: json.load(open(f"g/{t}.json"))
have = lambda t: os.path.exists(f"g/{t}.json.grad.pt")
norm = lambda g: sum(v.square().sum() for v in g.values()).sqrt().item()
def rel(x, y): return norm({k: x[k] - y[k] for k in y}) / norm(y)
def med(x, y): d = sorted(((x[k] - y[k]).norm() / y[k].norm()).item() for k in y if y[k].norm() > 0); return d[len(d) // 2]
r14, r16 = L("r14"), L("r16"); print("REF float32: 2.16.0 against 2.14.1 rel diff %.2e, norms %.6f %.6f, losses" % (rel(r16, r14), norm(r14), norm(r16)), R("r14")["loss"], R("r16")["loss"])
a, b = L("a1"), L("b1"); print("AGAINST FLOAT32: 2.14.1 bf16 error %.3e median tensor %.2e | 2.16.0 bf16 error %.3e median tensor %.2e" % (rel(a, r14), med(a, r14), rel(b, r14), med(b, r14)), "| losses", R("a1")["loss"][0], R("b1")["loss"][0]); print("2.16.0 against 2.14.1, bf16: %.2e" % rel(b, a))
for v, o in (("14", a), ("16", b)):
    T = [f"p{v}_{k}" for k in range(1, 7) if have(f"p{v}_{k}")]
    if T: print("SPREAD 2.%s: gradient change" % v, ["%.1e" % rel(L(t), o) for t in T], "error to float32", ["%.2e" % rel(L(t), r14) for t in T])
    for n in range(8): 
        if T: print("  step", n + 1, "unchanged %.4f" % R("a1" if v == "14" else "b1")["loss"][n], "changed", sorted(round(R(t)["loss"][n], 4) for t in T))

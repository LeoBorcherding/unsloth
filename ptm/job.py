"""Two real GPUs: every torch version, one venv each, the same cells. DRY=core:zoo:python runs tiny models on CPU with gloo."""
import json, os, shutil, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); CORE, ZOO = "1a7194bf97f60024bc0c43a2bc04262414c8811f", "fd46cc0bb5823119850938245a675635aa95322a"
VER = sys.argv[1]; DRY = os.environ.get("DRY", ""); T0 = time.time(); BUDGET = float(os.environ.get("BUDGET_MIN", 230)) * 60
WK = os.environ.get("WK") or os.path.join(H, "wk"); OUT = os.path.join(H, "out", "t" + VER); os.makedirs(OUT, exist_ok=True); os.makedirs(WK, exist_ok=True)
def sh(c, **k): print("+", c[:300], flush=True); return subprocess.run(c, shell=True, **k).returncode
V = [(VER, "")]
if DRY:
    core, zoo, py = DRY.split(":")
else:
    sh("nvidia-smi; df -h /root; free -g | head -2; nproc")
    core = zoo = ""
Q, S = ("trl-internal-testing/tiny-Qwen3ForCausalLM",) * 2 if DRY else (f"{H}/model", f"{H}/small")
M = f"{WK}/moe" if DRY else f"{H}/moe"; four = 0 if DRY else 1
MOE = f"""
import torch, transformers
tok = transformers.AutoTokenizer.from_pretrained({Q!r}); torch.manual_seed(0); small = {bool(DRY)}
c = transformers.Qwen3MoeConfig(vocab_size=len(tok), hidden_size=64 if small else 768, intermediate_size=128 if small else 1536, moe_intermediate_size=64 if small else 512,
    num_hidden_layers=2 if small else 4, num_attention_heads=2 if small else 12, num_key_value_heads=2 if small else 4, head_dim=32 if small else 64, num_experts=4 if small else 16,
    num_experts_per_tok=2 if small else 4, decoder_sparse_step=1, max_position_embeddings=4096, tie_word_embeddings=False, eos_token_id=tok.eos_token_id)
transformers.Qwen3MoeForCausalLM(c).to(torch.float16).save_pretrained({M!r}); tok.save_pretrained({M!r})
if not small:
    c = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=512, intermediate_size=1024, num_hidden_layers=6, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
        max_position_embeddings=4096, tie_word_embeddings=True, eos_token_id=tok.eos_token_id)
    transformers.Qwen3ForCausalLM(c).to(torch.float16).save_pretrained({S!r}); tok.save_pretrained({S!r})
"""
P = [("one", 1, "", 4), ("ddp", 2, "dp=2", 2), ("fsdp", 2, "dp=2,fsdp=1", 2), ("tp", 2, "tp=2", 4), ("pp", 2, "pp=2", 4)]
CELLS = [(f"moe-{n}", M, w, p, b, f"--four {four}") for n, w, p, b in P + [("ep", 2, "ep=2", 2)]]
CELLS = [(f"dense-{n}", Q, w, p, b, f"--four {four}") for n, w, p, b in P + [("cp", 2, "cp=2", 4)]] + CELLS
CELLS += [(f"moe16-{n}", M, w, p, b, "--four 0") for n, w, p, b in (P[0], P[3], P[4])]
CELLS += [(f"full-{n}", S, w, p, b, "--four 0 --full 1 --opt8 1" if not DRY else "--four 0 --full 1") for n, w, p, b in P[:3]]
CELLS += [("save-fsdp", Q, 2, "dp=2,fsdp=1", 2, f"--four {four} --save 4 --ckpt {WK}/ck"), ("resume-fsdp", Q, 2, "dp=2,fsdp=1", 2, f"--four {four} --ckpt {WK}/ck --resume {WK}/ck/checkpoint-4"),
          ("one-aa", Q, 1, "", 4, f"--four {four}")]
if os.environ.get("ONLY"): CELLS = [c for c in CELLS if c[0] in os.environ["ONLY"].split(",")]
res = {}
def save(): json.dump(res, open(f"{OUT}/res.json", "w"), indent=1)
for v, tv in V:
    env = dict(os.environ, UNSLOTH_IS_PRESENT="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="2", HF_HOME=f"{WK}/hf" if not DRY else os.environ.get("HF_HOME", ""))
    ve = f"{WK}/v{v}"
    if not DRY:
        py = f"{ve}/bin/python"; q = f"UV_CACHE_DIR={H}/uvc UV_PYTHON_DOWNLOADS=never {os.path.dirname(sys.executable)}/uv"; idx = "--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu132"
        rc = sh(f"{q} venv -q --python {sys.executable} {ve} && {q} pip install -q --python {py} --no-deps {idx} -r {H}/req_{v}.txt && {q} pip install -q --python {py} --no-deps {H}/whl/*.whl")
        res["install_" + v] = [rc, round(time.time() - T0)]; save()
        if rc: print("INSTALL FAILED"); sys.exit(1)
        T0 = time.time()
        r = subprocess.run([py, "-c", "import torch,json;print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.device_count(), torch.cuda.get_device_name(0), (torch.ones(4,4,device='cuda')@torch.ones(4,4,device='cuda')).sum().item())"], capture_output=True, text=True)
        print("ARCH", v, r.stdout, r.stderr[-600:], flush=True); res["arch_" + v] = r.stdout + r.stderr[-600:]; save()
        if r.returncode and not os.environ.get("NOGPU"): print("NO USABLE GPU", r.stderr[-300:]); sys.exit(7)
    if not os.path.isdir(M): assert not subprocess.run([py, "-c", MOE], env=env).returncode
    shutil.rmtree(f"{WK}/ck", ignore_errors=True)
    for i, (n, mdl, w, par, b, ex) in enumerate(CELLS):
        if time.time() - T0 > BUDGET: res[f"{v} {n}"] = "NOT RUN: time budget"; save(); continue
        o = f"{OUT}/{v}_{n}.json"; cwd = f"{WK}/cwd_{v}"; os.makedirs(cwd, exist_ok=True); e = dict(env, PYTHONPATH=f"{core}:{zoo}") if DRY else dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if par: e["UNSLOTH_PARALLEL"] = par
        if w == 1 and not DRY: e["CUDA_VISIBLE_DEVICES"] = "0"
        cmd = ([py, "-u"] if w == 1 else [py, "-m", "torch.distributed.run", "--nproc-per-node", str(w), "--master-port", str(29500 + i)]) + [f"{H}/train.py", "--model", mdl, "--out", o, "--bs", str(b)] + ex.split()
        t = time.time()
        with open(f"{OUT}/{v}_{n}.log", "wb") as f:
            try: rc = subprocess.run(["timeout", "-k", "20", "420"] + cmd, env=e, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
            except Exception as x: rc = repr(x)
        r = json.load(open(o)) if os.path.exists(o) else {}
        res[f"{v} {n}"] = dict(r, rc=rc); save()
        print("CELL", v, n, "rc", rc, round(time.time() - t), "s loss", r.get("loss"), "step", r.get("step_s"), "peak", r.get("peak"), flush=True)
        if rc: sh(f"grep -vE '^ *$' {OUT}/{v}_{n}.log | tail -25 | cut -c1-400")
    if not DRY: shutil.rmtree(ve, ignore_errors=True)
print("DONE", round((time.time() - T0) / 60), "min", flush=True)

import argparse, json, os, time
ap = argparse.ArgumentParser()
for k in ("model", "out", "ckpt", "resume"): ap.add_argument("--" + k, default="")
for k, d in (("bs", 4), ("steps", 8), ("save", 0), ("seq", 256), ("opt8", 0)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--four", type=int, default=1); ap.add_argument("--full", type=int, default=0)
a = ap.parse_args()
t0 = time.time()
import unsloth
from unsloth import FastLanguageModel
import torch, transformers, trl
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
if not (os.environ.get("DRY") or os.environ.get("NOGPU")): assert torch.cuda.is_available() and torch.cuda.device_count() >= world
print("ENV", rank, world, torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), unsloth.__file__, flush=True)
model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.seq, dtype=getattr(torch, os.environ["DT"]) if os.environ.get("DT") else None, load_in_4bit=bool(a.four), full_finetuning=bool(a.full))
if not a.full:
    model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing="unsloth")
W = ["red", "fox", "jumps", "over", "seven", "lazy", "dogs", "while", "it", "rains", "in", "the", "old", "town", "of", "Kyoto"]
rows = [{"text": " ".join(W[(i * 7 + j * (i % 5 + 1)) % 16] for j in range(40 + (i * 13) % 60)) + tok.eos_token} for i in range(256)]
extra = dict(save_strategy="steps", save_steps=a.save) if a.save else dict(save_strategy="no")
tr = SFTTrainer(model=model, processing_class=tok, train_dataset=Dataset.from_list(rows), args=SFTConfig(
    per_device_train_batch_size=a.bs, max_steps=a.steps, learning_rate=1e-3 if not a.full else 5e-5, warmup_steps=0, lr_scheduler_type="constant",
    logging_steps=1, optim="adamw_8bit" if a.opt8 else "adamw_torch", weight_decay=0.0, seed=3407, report_to="none",
    dataset_text_field="text", max_length=a.seq, output_dir=a.ckpt or a.out + "_tr", **extra))
P = float(os.environ.get("PERT", 0)); G = {}
named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
if P:
    g = torch.Generator().manual_seed(int(os.environ["PSEED"]))
    with torch.no_grad():
        for n, p in named: p.mul_(1 + P * torch.randn(p.shape, generator=g, dtype=torch.float32).to(p.dtype))
def keep(n):
    def f(p):
        if n not in G: G[n] = p.grad.detach().double().clone()
    return f
for n, p in named: p.register_post_accumulate_grad_hook(keep(n))
print("TRAINABLE", len(named), {str(p.dtype) for _, p in named}, flush=True)
class T(transformers.TrainerCallback):
    t = []
    def on_step_end(self, *_, **k):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.t.append(time.time())
tr.add_callback(T())
tr.train(resume_from_checkpoint=a.resume or None)
if torch.cuda.is_available(): print("CARD", rank, torch.cuda.current_device(), torch.cuda.get_device_properties(torch.cuda.current_device()).uuid, round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
if rank == 0:
    h = [x for x in tr.state.log_history if "loss" in x]
    r = dict(torch=torch.__version__, world=world, parallel=os.environ.get("UNSLOTH_PARALLEL", ""), loss=[x["loss"] for x in h],
        gn=[round(float(x.get("grad_norm") or 0), 4) for x in h], step_s=round(sorted(b - c for c, b in zip(T.t, T.t[1:]))[len(T.t) // 2 - 1], 3),
        peak=round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0, s=round(time.time() - t0), cls=type(tr.model).__name__)
    json.dump(r, open(a.out, "w")); print("RESULT", json.dumps(r), flush=True)
if torch.distributed.is_initialized(): torch.distributed.barrier(); torch.distributed.destroy_process_group()

assert len(G) == len(named), (len(G), len(named))
torch.save(G, a.out + ".grad.pt")

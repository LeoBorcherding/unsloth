# Benchmarks

## LoRA adapters

Compares LoRA adapters on a GGUF: what each one, and a stack of them, costs in speed. It doesn't
judge the answers.

**LoRA Adapters** sits between Quants and Sweep, and all three combine: rows = quants x LoRA
choices x the sweep's rows. On **Same as chat**, the default, every row runs the adapters chat has
loaded. Tick up to four adapters and set each one's scale (0 to 2, where 1 applies it as trained).
The first change starts from chat's own adapters and adds **No adapter** to compare against. Going
from one choice to several switches Sweep to None, as with quants; pick a setting after that to
combine them.

| rows | with 2 adapters | with 3 | with 4 |
|---|---|---|---|
| No adapter | 1 | 1 | 1 |
| Each adapter alone | 2 | 3 | 4 |
| Every pair | 1 | 3 | 6 |
| All of them | the pair | 1 | 1 |
| **Total** | **4** | **8** | **12** |

Untick "Stacked together too" to leave out the pairs and the full stack. An adapter runs at the same
scale in every row; stacked rows leave the scales out of their names, and the run's Details list them.

- `loraRows` in [`stores/benchmarks-store.ts`](stores/benchmarks-store.ts) makes the choices and
  `combineRows` in [`lib/bench-math.ts`](lib/bench-math.ts) joins them to the other lists.
- A row replaces chat's `--lora` and `--lora-scaled` arguments with its own and keeps every other
  extra argument. `variantLoad` does this with Run Settings' own helpers
  (`model-picker/model-config/lora-adapter-args.ts`).
- An adapter made for another model can't be ticked, when its file or training run names its base
  ([`lib/lora-fit.ts`](lib/lora-fit.ts)). When nothing names it, llama.cpp's refusal is the check:
  the adapter is tried once, then skipped on every quant with the reason.
- Chat gets its own adapters back after the run, also after Stop, unless "Restore chat's settings
  after" is off. Another model picked in the header runs without chat's adapters; another quant of
  chat's model keeps them.
- A loaded model that is itself a LoRA run is refused once adapters are picked, because Unsloth
  Studio adds that adapter to every load. Load its base GGUF instead.
- Only the account owner sees the dropdown, as with the LoRA row in Run Settings.
- API-key callers of `/api/benchmarks/runs` get the adapters' names and scales, not their paths.

# Benchmarks

## LoRA adapters sweep

Compares LoRA adapters on the loaded GGUF: what each one, and a stack of them, costs in speed. It
doesn't judge the answers.

Pick **LoRA adapters** under Sweep, then add up to four adapters and set each one's scale (0 to 2,
where 1 applies it as trained). The list is the one Run settings shows: adapters trained on the
loaded model first, then ones whose base is unknown, with other models' adapters behind "Show other
models". If chat has adapters loaded, the sweep starts from those.

| rows | with 2 adapters | with 3 | with 4 |
|---|---|---|---|
| No adapter (the baseline) | 1 | 1 | 1 |
| Each adapter alone | 2 | 3 | 4 |
| Every pair | 1 | 3 | 6 |
| All of them | the pair | 1 | 1 |
| **Total** | **4** | **8** | **12** |

Each row is one model load, so switch off the rows you don't need under Compare. An adapter runs at
the same scale in every row; stacked rows leave the scales out of their names, and the run's Details
list them.

- A row replaces chat's `--lora` and `--lora-scaled` arguments with its own and keeps every other
  extra argument. `variantLoad` in [`lib/bench-math.ts`](lib/bench-math.ts) does this with Run
  settings' own helpers (`model-picker/model-config/lora-adapter-args.ts`).
- Chat gets its own adapters back after the run, also after Stop, unless "Restore chat's settings
  after" is off. Every other sweep runs with the adapters chat has loaded.
- When adapters run as fast as no adapter, within the noise, "No adapter" is shown as the pick.
- A loaded model that is itself a LoRA run is refused, because Unsloth Studio adds that adapter to
  every load. Load its base GGUF instead.
- Only the account owner sees this sweep, as with the LoRA row in Run settings.
- API-key callers of `/api/benchmarks/runs` get the adapters' names and scales, not their paths.

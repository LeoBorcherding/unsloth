import sys, os
sys.path.insert(0, os.path.expanduser("~/.claude/skills/thick-charts"))
import thick_charts as tc

tc.thick_chart(
    panels = [{'title': 'GPU memory Unsloth Studio plans with', 'unit': 'GiB', 'groups': [
        ('Strix Halo, 32 GB RAM / 96 GB BIOS carve-out (simulated readings)', [
            ('main 5ba6ae8', 27.0, 'base'),
            ('this PR', 94.0, 'new', '3.5x'),
            ('HIP free (what the card has)', 95.0, 'rival'),
        ]),
        ('AMD DevLab gfx1151, 128 GB / 512 MiB carve-out (measured)', [
            ('main 5ba6ae8', 99.0, 'base'),
            ('this PR', 99.0, 'new', 'same'),
        ]),
    ]}],
    title = 'Linux Strix Halo: counting the BIOS carve-out',
    subtitle = 'A 96 GB carve-out goes from 27 GiB planned to 94 GiB; the common 512 MiB setup is unchanged.',
    meta = ['unslothai/unsloth#19551', 'llama.cpp HIP backend', 'bare-metal Linux'],
    footnote = ('2026-12-12. Top: real _get_gpu_memory code with stubbed HIP free 95 GiB, MemAvailable 28 GiB, '
                'carve-out 96 GiB (no 96 GB carve-out host available). Bottom: AMD DevLab Radeon 8060S, Ubuntu 24.04, '
                'kernel 7.0.0-43, torch 2.11.0+rocm7.13.0, base 5ba6ae8 vs head c30755b in one job (oobabooga/unsloth run 49032229099).'),
    out = 'carveout_budget', ncols = 1,
)

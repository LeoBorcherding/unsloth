import sys, os; sys.path.insert(0, os.path.expanduser('~/.claude/skills/thick-charts'))
import thick_charts as tc
g = 'Radeon 8060S (Strix Halo), 100 GiB GPU pool'
tc.thick_chart(
    panels=[
        {'title': 'Biggest load the badge calls "fits"', 'unit': 'GB', 'groups': [
            (g, [('main', 97, 'base'), ('this PR', 80, 'new')])]},
        {'title': 'Memory left for the OS at that load', 'unit': 'GB', 'groups': [
            (g, [('main', 3, 'base'), ('this PR', 20, 'new', '6.7x')])]},
    ],
    title='GGUF fit badges on a Strix Halo APU, main vs #23727',
    subtitle='main lets a model fill the whole pool; the PR keeps 20 GB for the OS.',
    meta=['real /api/system from the AMD DevLab gfx1151 runner', 'Ubuntu 24.04, kernel 7.0.0-43, ROCm 7.13', 'same payload replayed through both'],
    footnote='Dec 15: /api/system captured on oobabooga run 49617660724; Dec 17: replayed through use-gpu-info.ts + classifyGgufFit at main 9acad46834 and head 2126647439.',
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)), '13947_fit_budget'), ncols=2,
)

p = "tests/conftest.py"; s = open(p).read(); a = "    try:\n        import unsloth  # noqa: F401  # runs unsloth/import_fixes.py"
assert s.count(a) == 1
open(p, "w").write(s.replace(a, "    if os.environ.pop('FZ_NO_UNSLOTH', None): return\n" + a))

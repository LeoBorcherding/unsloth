"""Distribution invariants for the standalone plugin template."""
import tomllib
import unittest

import verify_sdk


class SdkDistributionTests(unittest.TestCase):
    def test_template_artifact_and_library_source(self):
        template = verify_sdk.ROOT / "crates/mimir-plugin-sdk/template"
        manifest = tomllib.loads((template / "mimir-plugin.toml").read_text())
        self.assertEqual(manifest["artifact"], "plugin.wasm")
        self.assertTrue((template / "src/lib.rs").is_file())


if __name__ == "__main__":
    unittest.main()

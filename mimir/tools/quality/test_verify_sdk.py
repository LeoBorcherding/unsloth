"""Distribution invariants for the standalone plugin template."""
import tomllib
import unittest

import verify_sdk


class SdkDistributionTests(unittest.TestCase):
    def test_template_artifact_and_library_source(self):
        template = verify_sdk.ROOT / "crates/mimir-plugin-sdk/template"
        manifest = tomllib.loads((template / "mimir-plugin.toml").read_text())
        self.assertEqual(manifest["artifact"], "plugin.wasm")
        cargo = tomllib.loads((template / "Cargo.toml").read_text())
        self.assertEqual(cargo["dependencies"]["mimir-plugin-sdk"], f"={verify_sdk.SDK_VERSION}")
        self.assertTrue((template / "src/lib.rs").is_file())

    def test_frontend_is_standalone_and_pins_packaged_sdk_contract(self):
        fixture = verify_sdk.ROOT / "tools/quality/fixtures/external-frontend"
        cargo = tomllib.loads((fixture / "Cargo.toml").read_text())
        self.assertIn("workspace", cargo)
        self.assertEqual(cargo["dependencies"]["mimir-plugin-sdk"], f"={verify_sdk.SDK_VERSION}")
        self.assertFalse(any(name.startswith("mimir-") and name != "mimir-plugin-sdk"
                             for name in cargo["dependencies"]))
        manifest = tomllib.loads((fixture / "mimir-plugin.toml").read_text())
        self.assertEqual(manifest["lifetime"], "runtime")
        self.assertEqual(manifest["frontends"], ["headless"])



if __name__ == "__main__":
    unittest.main()

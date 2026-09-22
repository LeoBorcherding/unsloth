"""Distribution invariants for the standalone plugin template."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tomllib
import unittest

import verify_sdk


class SdkDistributionTests(unittest.TestCase):
    def test_template_matches_canonical_package_version(self):
        sdk = verify_sdk.ROOT / "crates/mimir-plugin-sdk"
        package = tomllib.loads((sdk / "Cargo.toml").read_text())
        template = tomllib.loads((sdk / "template/Cargo.toml").read_text())
        self.assertEqual(verify_sdk.SDK_VERSION, package["package"]["version"])
        self.assertEqual(
            template["dependencies"]["mimir-plugin-sdk"], verify_sdk.SDK_VERSION
        )
        self.assertIn("workspace", template)

    def test_template_artifact_and_library_source(self):
        template = verify_sdk.ROOT / "crates/mimir-plugin-sdk/template"
        manifest = tomllib.loads((template / "mimir-plugin.toml").read_text())
        self.assertEqual(manifest["artifact"], "plugin.wasm")
        self.assertTrue((template / "src/lib.rs").is_file())


class HostBuildTests(unittest.TestCase):
    def test_host_build_reuses_cargo_target_and_reported_executable(self):
        cases = [
            (verify_sdk.ROOT / "target", {}, "debug/mimir"),
            (Path("/configured/cargo-target"), {}, "host-triple/debug/mimir.exe"),
            (Path("/env/cargo-target"), {"CARGO_TARGET_DIR": "/env/cargo-target"}, "debug/mimir"),
        ]
        for target, overrides, binary in cases:
            with self.subTest(target=target):
                executable = target / binary
                messages = [
                    {"reason": "compiler-artifact", "target": {"name": "dependency", "kind": ["lib"]}, "executable": None},
                    {"reason": "compiler-artifact", "target": {"name": "mimir", "kind": ["bin"]}, "executable": str(executable)},
                    {"reason": "build-finished", "success": True},
                ]
                env = {"HOME": "/original/home", **overrides}
                with patch.dict(verify_sdk.os.environ, env, clear=True), patch.object(
                    verify_sdk, "run", side_effect=[
                        SimpleNamespace(stdout=json.dumps({"target_directory": str(target)})),
                        SimpleNamespace(stdout="\n".join(map(json.dumps, messages))),
                    ]
                ) as run:
                    self.assertEqual(verify_sdk.build_host_cli(), executable)
                metadata, build = run.call_args_list
                self.assertEqual(metadata.args[0], [
                    "cargo", "metadata", "--locked", "--no-deps", "--format-version", "1",
                ])
                self.assertEqual(metadata.kwargs["env"]["HOME"], "/original/home")
                self.assertEqual(build.kwargs["env"]["HOME"], "/original/home")
                self.assertEqual(build.kwargs["env"]["CARGO_TARGET_DIR"], str(target))
                self.assertIn("--message-format=json", build.args[0])
                self.assertNotIn("--target", build.args[0])

    def test_missing_host_executable_is_an_error(self):
        with patch.object(verify_sdk, "run", side_effect=[
            SimpleNamespace(stdout=json.dumps({"target_directory": "/configured/target"})),
            SimpleNamespace(stdout=json.dumps({"reason": "build-finished", "success": True})),
        ]):
            with self.assertRaisesRegex(RuntimeError, "executable"):
                verify_sdk.build_host_cli()


if __name__ == "__main__":
    unittest.main()

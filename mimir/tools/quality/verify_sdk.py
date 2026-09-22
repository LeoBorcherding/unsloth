#!/usr/bin/env python3
"""Build and run the packaged SDK template outside the Cargo workspace."""
from pathlib import Path
import json
import os
import shutil

import queue
import threading
import subprocess
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "target/sdk-verification"
SDK_VERSION = tomllib.loads(
    (ROOT / "crates/mimir-plugin-sdk/Cargo.toml").read_text()
)["package"]["version"]


def run(command, *, cwd=ROOT, env=None, capture=False):
    print("+", " ".join(map(str, command)), flush=True)
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        capture_output=capture,
    )


def build_host_cli() -> Path:
    # Resolve Cargo configuration before isolating HOME for the plugin smoke test.
    env = dict(os.environ, CARGO_BUILD_JOBS="4")
    metadata = json.loads(run([
        "cargo", "metadata", "--locked", "--no-deps", "--format-version", "1",
    ], env=env, capture=True).stdout)
    env = dict(env, CARGO_TARGET_DIR=metadata["target_directory"])
    built = run([
        "cargo", "build", "--locked", "-p", "mimir-cli", "--message-format=json",
    ], env=env, capture=True)
    # Cargo knows the executable suffix and any configured build-target subdirectory.
    for line in built.stdout.splitlines():
        message = json.loads(line)
        if (
            message.get("reason") == "compiler-artifact"
            and message["target"]["name"] == "mimir"
            and "bin" in message["target"]["kind"]
            and message.get("executable")
        ):
            return Path(message["executable"])
    raise RuntimeError("Cargo did not report the mimir host executable")


def acp_counter_smoke(cli: Path, cwd: Path, env: dict[str, str]) -> None:
    """Dispatch the installed command twice through a real provider-free ACP session."""
    child = subprocess.Popen(
        [cli, "acp"],
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    messages: queue.Queue[dict | None] = queue.Queue()
    stderr: list[str] = []

    def read_stdout() -> None:
        assert child.stdout is not None
        for line in child.stdout:
            messages.put(json.loads(line))
        messages.put(None)

    def read_stderr() -> None:
        assert child.stderr is not None
        stderr.extend(child.stderr)

    stdout_task = threading.Thread(target=read_stdout)
    stderr_task = threading.Thread(target=read_stderr)
    stdout_task.start()
    stderr_task.start()
    transcript = []
    request_id = 0

    def call(method: str, params: dict) -> tuple[dict, list[dict]]:
        nonlocal request_id
        request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
        }
        assert child.stdin is not None
        child.stdin.write(json.dumps(request) + "\n")
        child.stdin.flush()
        frames = []
        while True:
            try:
                frame = messages.get(timeout=30)
            except queue.Empty as error:
                raise RuntimeError(f"ACP response deadline for {method}") from error
            if frame is None:
                raise RuntimeError(f"ACP exited during {method}: {''.join(stderr)}")
            transcript.append(frame)
            frames.append(frame)
            if frame.get("id") == request_id:
                if "error" in frame:
                    raise RuntimeError(f"ACP {method} failed: {frame['error']}")
                return frame["result"], frames

    def prompt(session_id: str, expected: str) -> None:
        result, frames = call("session/prompt", {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "/counter"}],
        })
        if result.get("stopReason") != "end_turn":
            raise RuntimeError(f"ACP command did not end its turn: {result}")
        text = "".join(
            frame.get("params", {}).get("update", {}).get("content", {}).get("text", "")
            for frame in frames
            if frame.get("method") == "session/update"
            and frame.get("params", {}).get("update", {}).get("sessionUpdate")
            == "agent_message_chunk"
        )
        if text != expected:
            raise RuntimeError(f"ACP /counter returned {text!r}, expected {expected!r}")

    try:
        initialized, _ = call("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        if initialized.get("protocolVersion") != 1:
            raise RuntimeError(f"unexpected ACP initialization: {initialized}")
        session, _ = call("session/new", {"cwd": str(cwd), "mcpServers": []})
        session_id = session["sessionId"]
        prompt(session_id, "Count: 1")
        prompt(session_id, "Count: 2")
        catalogs = [
            frame["params"]["update"]["availableCommands"]
            for frame in transcript
            if frame.get("method") == "session/update"
            and frame.get("params", {}).get("update", {}).get("sessionUpdate")
            == "available_commands_update"
        ]
        if not catalogs or "counter" not in {
            command["name"] for command in catalogs[-1]
        }:
            raise RuntimeError("ACP command catalog did not advertise counter")
        call("session/close", {"sessionId": session_id})
    finally:
        if child.stdin is not None and not child.stdin.closed:
            child.stdin.close()
        try:
            status = child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                status = child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                status = child.wait(timeout=5)
        stdout_task.join()
        stderr_task.join()
    if status != 0:
        raise RuntimeError(f"ACP exited with {status}: {''.join(stderr)}")


def main() -> int:
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    package_target = WORK / "package-target"
    package_env = dict(os.environ, CARGO_BUILD_JOBS="4", CARGO_TARGET_DIR=str(package_target))
    run([
        "cargo", "package", "--locked", "--allow-dirty",
        "-p", "mimir-plugin-sdk",
    ], env=package_env)
    archive = package_target / "package" / f"mimir-plugin-sdk-{SDK_VERSION}.crate"
    with tarfile.open(archive) as bundle:
        names = bundle.getnames()
        wit_files = [name for name in names if "/wit/" in name and name.endswith(".wit")]
        wit_prefix = f"mimir-plugin-sdk-{SDK_VERSION}/wit/"
        packaged_wit = sorted(
            name[len(wit_prefix):] for name in wit_files if name.startswith(wit_prefix)
        )
        checkout_wit = sorted(
            str(path.relative_to(ROOT / "crates/mimir-plugin-sdk/wit"))
            for path in (ROOT / "crates/mimir-plugin-sdk/wit").rglob("*.wit")
        )
        if packaged_wit != checkout_wit:
            raise RuntimeError(
                f"SDK package WIT set {packaged_wit} does not match the checkout {checkout_wit}"
            )
        bundle.extractall(WORK / "extracted")
    sdk = WORK / "extracted" / f"mimir-plugin-sdk-{SDK_VERSION}"
    fixture = WORK / "external-counter"
    # Cargo excludes nested packages, so copy the standalone template separately.
    shutil.copytree(ROOT / "crates/mimir-plugin-sdk/template", fixture)
    manifest = fixture / "Cargo.toml"
    text = manifest.read_text()
    dependency = tomllib.loads(text)["dependencies"]["mimir-plugin-sdk"]
    if dependency != SDK_VERSION:
        raise RuntimeError(
            f"template SDK dependency {dependency!r} differs from package {SDK_VERSION}"
        )
    text = text.replace(
        f'mimir-plugin-sdk = "{SDK_VERSION}"',
        f'mimir-plugin-sdk = {{ path = "{sdk}" }}',
    )
    if str(ROOT / "crates/mimir-plugin-sdk") in text:
        raise RuntimeError("external fixture references the SDK source checkout")
    manifest.write_text(text)

    external_target = WORK / "build"
    env = dict(os.environ, CARGO_BUILD_JOBS="4", CARGO_TARGET_DIR=str(external_target))
    run(["cargo", "generate-lockfile"], cwd=fixture, env=env)
    metadata = json.loads(run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=fixture,
        env=env,
        capture=True,
    ).stdout)
    sdk_package = next(package for package in metadata["packages"] if package["name"] == "mimir-plugin-sdk")
    if not Path(sdk_package["manifest_path"]).is_relative_to(sdk):
        raise RuntimeError(f"SDK resolved outside extracted package: {sdk_package['manifest_path']}")
    run([
        "cargo", "build", "--locked", "--target", "wasm32-wasip2", "--release",
    ], cwd=fixture, env=env)
    artifact = external_target / "wasm32-wasip2/release/mimir_counter.wasm"
    run(["wasm-tools", "validate", artifact])
    shutil.copy2(artifact, fixture / "plugin.wasm")

    checkout = str(ROOT / "crates/mimir-plugin-sdk")
    for path in fixture.rglob("*"):
        if path.is_file() and path.suffix in {".toml", ".lock", ".rs"}:
            if checkout in path.read_text(errors="ignore"):
                raise RuntimeError(f"source-checkout reference remains in {path}")

    cli = build_host_cli()

    tool_home = Path.home()

    cli_env = dict(
        os.environ,
        HOME=str(WORK / "home"),

        CARGO_HOME=os.environ.get("CARGO_HOME", str(tool_home / ".cargo")),
        RUSTUP_HOME=os.environ.get("RUSTUP_HOME", str(tool_home / ".rustup")),
        MIMIR_CODING_AGENT_DIR=str(WORK / "agent"),
    )
    Path(cli_env["HOME"]).mkdir()
    Path(cli_env["MIMIR_CODING_AGENT_DIR"]).mkdir()
    checked = run([cli, "plugin", "check", fixture], env=cli_env, capture=True)
    if "Compatible: example.counter 0.1.0" not in checked.stdout:
        raise RuntimeError(checked.stdout + checked.stderr)
    run([cli, "plugin", "install", fixture], env=cli_env)
    listed = run([cli, "plugin", "list"], env=cli_env, capture=True)
    if "example.counter 0.1.0 [compatible]" not in listed.stdout:
        raise RuntimeError(listed.stdout + listed.stderr)
    acp_env = {
        "HOME": cli_env["HOME"],
        "MIMIR_CODING_AGENT_DIR": cli_env["MIMIR_CODING_AGENT_DIR"],
        "MIMIR_MODELS_PATH": str(WORK / "absent-model-catalog.json"),
        "MIMIR_DISABLE_MODELS_FETCH": "1",
        "MIMIR_HYPERLINKS": "0",
        "NO_COLOR": "1",
    }
    try:
        acp_counter_smoke(cli, fixture, acp_env)
    finally:
        run([cli, "plugin", "remove", "example.counter"], env=cli_env)
        final_list = run([cli, "plugin", "list"], env=cli_env, capture=True)
        if "No plugins installed." not in final_list.stdout:
            raise RuntimeError(final_list.stdout + final_list.stderr)
    print("Packaged SDK external build and isolated CLI workflow verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

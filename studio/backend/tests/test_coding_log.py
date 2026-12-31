# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Mimir's log in Settings: it keeps why Mimir stopped, and nothing a person or a model wrote."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import pytest

from core import coding_components as components
from core import coding_log
from core.coding_log import CodingLog
from core.coding_runtime import CodingRuntime, CodingRuntimeError
from utils import debug_log_export, debug_log_reader, debug_log_sources

from .coding_component_fixtures import catalog, development_bundle

PRIVATE = "purple walrus"
KEY = "Zq3vX9_madeUpKey" * 3
NEVER_SHOWN = [
    f"{PRIVATE} as a line of its own",
    f'{{"role":"user","content":"{PRIVATE}"}}',
    f"  left: {PRIVATE!r}",
    f'Error: invalid type: string "{PRIVATE}", expected a map at line 1 column 5',
    f"Error: unknown variant `{PRIVATE}`, expected one of `ask`, `auto`",
    f'Plugin warning: said "{PRIVATE} \\"twice\\" {PRIVATE}',
    f"Error: refused with Authorization: Bearer {KEY}",
    "Error: download failed for hf_" + "EfGh" * 9,
    f"Error: GET https://leo:{KEY}@example.com/x",
    f"Error: {PRIVATE} " + "x" * coding_log._MAX_LINE_BYTES,
]
PANIC = [
    "",
    "thread 'tokio-runtime-worker' (4127) panicked at crates/mimir-cli/src/ui.rs:12:5:",
    f"byte index 9 is not a char boundary; it is inside 'é' (bytes 8..10) of `{PRIVATE} é",
    f"and the {PRIVATE} goes on`",
    "",
    "thread 'main' (4126) panicked at crates/mimir-cli/src/main.rs:3:9:",
    f"Error: {PRIVATE} without quotes",
    f"Plugin warning: {PRIVATE} on the next line",
    "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace",
]


@pytest.fixture(autouse = True)
def no_failures_yet():
    # Two attempts back is all that is remembered.
    coding_log.next_attempt()
    coding_log.next_attempt()


def logs() -> list[str]:
    """Each Mimir log, newest first, after checking that the screen and the export show the same."""
    sources = [s for s in debug_log_sources.list_sources() if s.family == "mimir"]
    texts = [Path(source.realpath).read_text(encoding = "utf-8") for source in sources]
    with zipfile.ZipFile(debug_log_export.build_log_archive()) as archive:
        exported = "\n".join(
            archive.read(name).decode() for name in archive.namelist() if name.startswith("mimir")
        )
    for source, text in zip(sources, texts):
        assert debug_log_reader.read_tail(Path(source.realpath)).lines == text.splitlines()
        assert all(line in exported for line in text.splitlines())
    return texts


def messages(text: str) -> list[str]:
    return [re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", "", line) for line in text.splitlines()]


def launch(monkeypatch, code: str) -> None:
    """Every Mimir process becomes this Python program."""
    spawn = asyncio.create_subprocess_exec

    async def child(*_args, **options):
        return await spawn(sys.executable, "-c", code, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", child)


def says(lines: list[str], code: int) -> str:
    output = "\n".join(lines).encode()
    return f"import sys; sys.stderr.buffer.write({output!r}); sys.stderr.flush(); sys.exit({code})"


async def crash(
    monkeypatch,
    lines: list[str],
    code: int = 1,
    executable: str = "mimir",
) -> str:
    async def ready(*_args):
        return components.Setup("ready", versions = "Mimir 0.2.55")

    monkeypatch.setattr(components, "prepare", ready)
    launch(monkeypatch, says(lines, code))
    runtime = CodingRuntime(executable)
    try:
        await runtime.start()
        await asyncio.wait_for(runtime._reader, 10)
        await asyncio.wait_for(runtime._shutdown_task, 10)
    finally:
        await runtime.close()
    (text,) = logs()
    return text


@pytest.mark.asyncio
async def test_a_crash_at_start_leaves_its_reason(monkeypatch):
    # What Mimir 0.2.55 prints for a plugin with a broken manifest: it shows the file's own lines.
    reason = (
        "Error: frontend studio.frontend must be installed, enabled, headless-eligible, and "
        "runtime-lifetime: …/x · manifest: invalid strict manifest: TOML parse error at line 1, column 1"
    )
    excerpt = ["  |", f'1 | id = "{PRIVATE}"', "  | ^^^^^^^^"]
    printed = reason.replace("…/x", "/plugins/x")
    text = await crash(monkeypatch, [printed, *excerpt, "missing field `manifest_version`"])
    assert messages(text) == [
        "Starting managed engine.",
        "mimir plugin run studio.frontend",
        "Mimir 0.2.55",
        reason,
        "(3 more lines not shown)",
        "missing field `manifest_version`",
        "Exited with code 1.",
    ]


@pytest.mark.asyncio
async def test_a_crash_faster_than_the_disk_still_leaves_its_reason(monkeypatch):
    opened = coding_log.ManagedEngineLog.open

    def slowly(engine):
        time.sleep(1)
        return opened(engine)

    monkeypatch.setattr(coding_log.ManagedEngineLog, "open", slowly)
    text = await crash(monkeypatch, ["Error: gone at once"])
    assert messages(text)[-2:] == ["Error: gone at once", "Exited with code 1."]


@pytest.mark.asyncio
async def test_a_panic_leaves_its_place_but_not_its_message(monkeypatch):
    text = await crash(monkeypatch, PANIC, 101)
    assert messages(text)[3:] == [
        PANIC[1],
        "(2 more lines not shown)",
        PANIC[5],
        "(3 more lines not shown)",
        "Exited with code 101.",
    ]


@pytest.mark.asyncio
async def test_nothing_private_reaches_the_log(monkeypatch):
    text = await crash(monkeypatch, [*NEVER_SHOWN, "Error: kept", *PANIC])
    assert "Error: kept" in text
    for private in ("purple", "walrus", KEY, "EfGhEfGh"):
        assert private not in text


@pytest.mark.asyncio
async def test_the_keys_given_to_mimir_are_masked_in_any_shape(monkeypatch):
    monkeypatch.setattr("secrets.token_urlsafe", lambda _size: "plain words as a key")
    text = await crash(monkeypatch, ["Error: refused plain words as a key"])
    assert "Error: refused <redacted>" in text and "plain words" not in text


@pytest.mark.asyncio
async def test_keys_in_the_environment_are_masked_while_mimir_runs(monkeypatch):
    monkeypatch.setenv("MY_PROVIDER_API_KEY", "open sesame")
    text = await crash(monkeypatch, ["Error: refused open sesame"])
    assert "Error: refused <redacted>" in text and "sesame" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["install", "list"])
async def test_the_keys_given_to_a_setup_step_are_masked(monkeypatch, step):
    monkeypatch.setattr("secrets.token_urlsafe", lambda _size: "plain words as a key")
    monkeypatch.setenv("MY_PROVIDER_API_KEY", "open sesame")
    monkeypatch.setenv("OTHER_TOKEN", "open sesame and more")
    runtime = CodingRuntime("mimir")
    runtime._connection_origin = "http://127.0.0.1:1"
    env = runtime._environment()
    assert env["UNSLOTH_CODING_TERMINAL_KEY"] == "plain words as a key"
    launch(monkeypatch, says(["Error: plain words as a key", "Error: open sesame and more"], 1))
    with pytest.raises(ValueError):
        await components._run("mimir", env, step, "x")
    await runtime.close()
    (text,) = logs()
    assert messages(text)[2:4] == ["Error: <redacted>", "Error: <redacted>"]


@pytest.mark.parametrize("size", [1, 7, 8192])
def test_a_line_split_between_reads_is_judged_whole(size):
    log = CodingLog.open("mimir")
    output = "\n".join([*NEVER_SHOWN, "Error: kept"]).encode()
    for start in range(0, len(output), size):
        log.feed(output[start : start + size])
    log.finish("Exited with code 1.")
    (text,) = logs()
    assert messages(text)[-2:] == ["Error: kept", "Exited with code 1."]
    for private in ("purple", "walrus", KEY, "EfGhEfGh"):
        assert private not in text


@pytest.mark.asyncio
async def test_a_failed_setup_step_is_logged_once(monkeypatch):
    launch(monkeypatch, says(["Error: the plugin folder can't be read", PRIVATE], 1))
    for _ in range(3):
        assert (await components.prepare("mimir", {}, None)).state == "incompatible"
    (text,) = logs()
    assert messages(text)[1:] == [
        "mimir plugin list --json",
        "Error: the plugin folder can't be read",
        "(1 more line not shown)",
        "Exited with code 1.",
    ]


@pytest.mark.asyncio
async def test_a_failure_that_comes_back_after_a_working_setup_is_logged_again(monkeypatch):
    fails = says(["Error: the plugin folder can't be read"], 1)
    works = f"print({json.dumps(catalog())!r})"
    states = []
    for code in (fails, fails, works, fails, fails):
        with monkeypatch.context() as patch:
            launch(patch, code)
            states.append((await components.prepare("mimir", {}, None)).state)
    assert states == ["incompatible", "incompatible", "ready", "incompatible", "incompatible"]
    first, second = logs()
    assert messages(first) == messages(second)


@pytest.mark.asyncio
async def test_a_failure_is_logged_once_its_log_can_be_opened(monkeypatch):
    launch(monkeypatch, says(["Error: the plugin folder can't be read"], 1))
    with monkeypatch.context() as patch:
        patch.setattr(coding_log.ManagedEngineLog, "open", lambda _engine: None)
        await components.prepare("mimir", {}, None)
    assert logs() == []
    for _ in range(3):
        await components.prepare("mimir", {}, None)
    assert len(logs()) == 1


@pytest.mark.asyncio
async def test_two_steps_that_keep_failing_are_each_logged_once(monkeypatch, tmp_path):
    bundle = development_bundle(tmp_path)

    async def run(executable, _env, *args):
        if args[0] == "list" or args[1].endswith("git-workspace"):
            command = coding_log.command(executable, *args)
            await components._failed(command, "Exited with code 1.")
            raise ValueError
        return b""

    monkeypatch.setattr(components, "_run", run)
    for _ in range(3):
        assert (await components.prepare("mimir", {}, bundle)).state == "incompatible"
    assert sorted(messages(text)[1] for text in logs()) == [
        "mimir plugin install git-workspace",
        "mimir plugin list --json",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["install", "list"])
async def test_a_setup_step_that_floods_stderr_keeps_only_its_end(monkeypatch, step):
    # 65 bytes a line, so the cut falls inside one, and its rest could be part of a key.
    launch(
        monkeypatch,
        f"import sys; sys.stderr.buffer.write(b'Error: api_key={KEY}.\\n' * 200_000 + b'Error: the reason\\n'); sys.exit(1)",
    )
    kept = []
    monkeypatch.setattr(coding_log, "record_failure", lambda *args: kept.append(args[1]))
    with pytest.raises(ValueError):
        await components._run("mimir", {}, step, "x")
    (output,) = kept
    assert len(output) <= 2 * coding_log.MAX_SETUP_BYTES
    assert output.endswith(b"Error: the reason\n")
    assert all(line.startswith(b"Error: ") for line in output.splitlines())


@pytest.mark.asyncio
async def test_a_setup_step_that_hangs_leaves_what_it_said(monkeypatch):
    printed = f"Error: still waiting\nError: api_key={KEY[:20]}"
    code = f"import sys, time; sys.stderr.write({printed!r}); sys.stderr.flush(); time.sleep(60)"
    launch(monkeypatch, code)
    wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "wait_for", lambda step, timeout: wait_for(step, 3))
    with pytest.raises(asyncio.TimeoutError):
        await components._run("mimir", {}, "list", "--json")
    (text,) = logs()
    # The last line was cut off, so it could end in part of a key.
    assert messages(text)[2:] == ["Error: still waiting", "Stopped: it took too long."]


@pytest.mark.asyncio
async def test_a_missing_mimir_is_logged_before_it_is_ever_started(monkeypatch, tmp_path):
    for _ in range(3):
        assert (await components.prepare(str(tmp_path / "gone"), {}, None)).state == "missing"
    (text,) = logs()
    assert messages(text)[1] == "gone plugin list --json"
    assert messages(text)[2].startswith("Could not be started: ")
    assert tmp_path.name not in text


@pytest.mark.asyncio
async def test_a_missing_plugin_file_is_logged(monkeypatch, tmp_path):
    assert (await components.prepare("mimir", {}, str(tmp_path))).state == "incompatible"
    (text,) = logs()
    assert messages(text)[1] == "Checking studio.frontend"
    assert "FileNotFoundError" in text and "mimir-plugin.toml" in text
    assert tmp_path.name not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [PRIVATE, f'["{PRIVATE}"]'])
async def test_a_plugin_list_that_cannot_be_read_is_logged_without_it(monkeypatch, answer):
    launch(monkeypatch, f"print({answer!r})")
    assert (await components.prepare("mimir", {}, None)).state == "incompatible"
    (text,) = logs()
    assert "Its plugin list can't be read" in text and PRIVATE not in text


@pytest.mark.parametrize(
    "home, line, shown",
    [
        (
            "/Users/jo smith",
            "/Users/jo smith/.unsloth/settings.json · settings: bad",
            "…/settings.json · settings: bad",
        ),
        ("/Users/jo", "/Users/jo/a; /Users/joan/b/c.json", "…/c.json"),
        ("/Users/jo", "/private/tmp/My Project/x.toml and /opt/mimir", "…/mimir"),
        (
            "C:\\Users\\Jo Smith",
            "\\\\?\\C:\\Users\\Jo Smith\\x.json: c:/users/jo smith/y",
            "…/y",
        ),
        ("C:\\Users\\Jo", "D:\\Work\\Secret Client\\x.json, \\\\nas\\jo\\y", "…/y"),
        ("/Users/jo", "Error: /tmp/O'Connor `a\" b:  c/work/x.toml: bad", "Error: …/x.toml: bad"),
        ("/Users/jo", "file:///srv/Secret Client/x.toml", "…/x.toml"),
        ("/Users/jo", "Error: can't read /Users/jo", "Error: can't read ~"),
        (
            "/",
            "crates/mimir-cli/src/ui.rs:12:5 https://example.com/a/b",
            "crates/mimir-cli/src/ui.rs:12:5 https://example.com/a/b",
        ),
    ],
)
def test_a_path_keeps_its_file_but_not_its_folders(monkeypatch, home, line, shown):
    monkeypatch.setattr(coding_log.os.path, "expanduser", lambda _path: home)
    assert coding_log._without_folders(line) == shown


@pytest.mark.parametrize(
    "line, shown",
    [
        ('/srv/Secret"Client/x.toml: bad', "…/<not shown>"),
        ('/srv/Secret "Client" Work/x.toml: bad', "…/x.toml: bad"),
        ('/home/me/Secret"Client/x.toml: bad', "…/<not shown>"),
        (
            '/srv/a/x.toml: found "Secret a/b Client", expected 1',
            "…/x.toml: found <not shown>, expected 1",
        ),
        ("/srv/a/x.toml: api_key=aB3dE5fG7hJ9/kL1mN3pQ5rS7", "…/x.toml: api_key=<redacted>"),
        ("/srv/a/x.toml: refused Secret/Client", "…/x.toml: refused <redacted>"),
    ],
)
def test_a_path_next_to_a_quote_or_a_key_leaves_no_half_of_it(monkeypatch, line, shown):
    monkeypatch.setattr(coding_log.os.path, "expanduser", lambda _path: "/home/me")
    log = CodingLog.open("mimir", ["Secret/Client"])
    log.feed(f"Error: {line}\n".encode())
    log.finish("Exited with code 1.")
    (text,) = logs()
    assert messages(text)[2] == f"Error: {shown}"


@pytest.mark.asyncio
async def test_no_folder_of_the_user_reaches_the_log(monkeypatch, tmp_path):
    lines = [f"Error: {tmp_path / 'settings.json'} · settings: bad", f"Error: {Path.home() / 'x'}"]
    text = await crash(monkeypatch, lines, executable = str(tmp_path / "mimir"))
    assert "mimir plugin run studio.frontend" in text and "settings.json · settings: bad" in text
    assert tmp_path.name not in text and str(Path.home()) not in text


@pytest.mark.asyncio
async def test_a_wrong_set_of_plugins_is_logged_with_its_versions(monkeypatch):
    found = catalog()
    found["packages"][1].update(version = "0.5.0", compatible = False)
    del found["packages"][2]
    launch(monkeypatch, f"print({json.dumps(found)!r})")
    setup = await components.prepare("mimir", {}, None)
    (text,) = logs()
    frontend = components.PLUGINS[components.FRONTEND][1]
    assert messages(text)[-1] == (
        f"Mimir {components.HOST}, studio.frontend {frontend}, studio.sandbox-terminal 0.5.0 not compatible, "
        f"dev.mimir.git-workspace not installed. {setup.message}"
    )


@pytest.mark.asyncio
async def test_a_mimir_that_cannot_be_started_is_logged(monkeypatch, tmp_path):
    async def ready(*_args):
        return components.Setup("ready")

    monkeypatch.setattr(components, "prepare", ready)
    runtime = CodingRuntime(str(tmp_path / "gone"))
    with pytest.raises(CodingRuntimeError):
        await runtime.start()
    await runtime.close()
    (text,) = logs()
    assert messages(text)[2].startswith("Could not be started: ")
    assert "No such file" in text or "cannot find" in text


@pytest.mark.asyncio
async def test_a_failed_start_is_logged_again_once_mimir_has_run(monkeypatch):
    spawn = asyncio.create_subprocess_exec
    works = False

    async def child(_executable, _plugin, step, *_args, **options):
        if step == "run" and not works:
            raise FileNotFoundError(2, "No such file or directory")
        code = f"print({json.dumps(catalog())!r})" if step == "list" else ""
        return await spawn(sys.executable, "-c", code, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", child)
    first, second = CodingRuntime("mimir"), CodingRuntime("mimir")
    for runtime, works in ((first, False), (first, False), (first, True), (second, False)):
        if works:
            await runtime.start()
            await asyncio.wait_for(runtime._stderr, 10)
            await runtime.close()
        else:
            with pytest.raises(CodingRuntimeError):
                await runtime.start()
    await second.close()
    assert [messages(text)[-1] for text in logs()] == [
        "Could not be started: No such file or directory",
        "Exited with code 0.",
        "Could not be started: No such file or directory",
    ]


@pytest.mark.asyncio
async def test_code_works_when_the_log_cannot_be_opened(monkeypatch):
    monkeypatch.setattr(coding_log.ManagedEngineLog, "open", lambda _engine: None)
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", says(["Error: x"], 0), stderr = asyncio.subprocess.PIPE
    )
    runtime = CodingRuntime("mimir")
    runtime.process = process
    await asyncio.wait_for(runtime._drain_stderr(), 10)
    assert process.returncode == 0 and logs() == []

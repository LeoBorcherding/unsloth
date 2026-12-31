# SPDX-License-Identifier: AGPL-3.0-only
"""Check the installed Mimir host and its headless plugins as a set."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import anyio
from packaging.version import InvalidVersion, Version

from core import coding_log

FRONTEND = "studio.frontend"
TERMINAL = "studio.sandbox-terminal"
GIT = "dev.mimir.git-workspace"
# Pre-1.0 contracts can change on each minor release. Accept maintenance releases.
HOST = "0.2.55"
PLUGINS = {
    FRONTEND: ("studio-frontend", "0.2.2", "runtime"),
    TERMINAL: ("studio-sandbox-terminal", "0.6.1", "session"),
    GIT: ("git-workspace", "0.4.0", "session"),
}


@dataclass(frozen = True)
class Setup:
    state: str
    message: str | None = None
    git_enabled: bool = False
    # For Mimir's log.
    versions: str = field(default = "", compare = False)


def _supports(value: str, minimum: str) -> bool:
    try:
        version = Version(value)
        floor = Version(minimum)
        return (
            (version.major, version.minor) == (floor.major, floor.minor)
            and version >= floor
            and not version.is_prerelease
        )
    except (InvalidVersion, TypeError):
        return False


def check_catalog(catalog: dict, *, allow_git: bool = True) -> Setup:
    if not _supports(catalog.get("runtime_version"), HOST):
        return Setup(
            "incompatible",
            f"Update Mimir and its Studio plugins together. Code needs Mimir {HOST} or a compatible patch release.",
        )
    packages = {p["id"]: p for p in catalog["packages"]}
    git_enabled = False
    for plugin_id, (_, version, lifetime) in PLUGINS.items():
        plugin = packages.get(plugin_id)
        available = bool(
            plugin
            and plugin.get("compatible") is True
            and _supports(plugin.get("version"), version)
            and plugin.get("lifetime") == lifetime
            and isinstance(plugin.get("enabled_frontends"), list)
            and "headless" in plugin["enabled_frontends"]
        )
        if plugin_id == GIT:
            # Git is optional. Other Code commands must still work without it.
            git_enabled = available and allow_git
            continue
        if not available:
            # The terminal plugin also enforces approvals for ordinary file edits.
            if not plugin:
                return Setup("missing", f"Install the {plugin_id} plugin to use Code.")
            return Setup(
                "incompatible",
                f"Code needs {plugin_id} {version} enabled for headless use. Update the Studio plugins together.",
            )
    return Setup("ready", git_enabled = git_enabled)


def _versions(catalog: dict) -> str:
    packages = {p["id"]: p for p in catalog["packages"]}
    found = [f"Mimir {catalog.get('runtime_version')}"]
    for plugin_id in PLUGINS:
        plugin = packages.get(plugin_id)
        if not plugin:
            found.append(f"{plugin_id} not installed")
            continue
        state = "" if plugin.get("compatible") is True else " not compatible"
        found.append(f"{plugin_id} {plugin.get('version')}{state}")
    return ", ".join(found)


async def _failed(
    command: str,
    reason: str,
    output: bytes = b"",
    hidden: Iterable[str] = (),
) -> None:
    await asyncio.to_thread(coding_log.record_failure, command, output, reason, hidden)


async def _run(executable: str, env: dict[str, str], *args: str) -> bytes:
    # First-time Wasm compilation may take several minutes. Only explicit
    # development packages are installed. The page never shows process logs or paths.
    install = args[0] == "install"
    command = coding_log.command(executable, *args)
    try:
        proc = await asyncio.create_subprocess_exec(
            executable,
            "plugin",
            *args,
            stdin = asyncio.subprocess.DEVNULL,
            stdout = asyncio.subprocess.DEVNULL if install else asyncio.subprocess.PIPE,
            stderr = asyncio.subprocess.PIPE,
            env = env,
        )
    except OSError as exc:
        await _failed(command, f"Could not be started: {exc.strerror or type(exc).__name__}")
        raise
    stderr = bytearray()
    try:
        _, _, *stdout = await asyncio.wait_for(
            asyncio.gather(
                coding_log.keep_last_lines(proc.stderr, stderr),
                proc.wait(),
                *(() if install else (proc.stdout.read(),)),
            ),
            timeout = 600 if install else 120,
        )
    except asyncio.TimeoutError:
        # Without the last line, which could be cut inside a credential.
        said = bytes(stderr[: stderr.rfind(b"\n") + 1])
        await _failed(command, "Stopped: it took too long.", said, coding_log.keys_in(env))
        raise
    finally:
        if proc.returncode is None:
            with anyio.CancelScope(shield = True):
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.communicate()
    if proc.returncode:
        await _failed(
            command, f"Exited with code {proc.returncode}.", bytes(stderr), coding_log.keys_in(env)
        )
        raise ValueError("Mimir rejected the package or catalog")
    return b"".join(stdout)


def _development_package(root: Path, plugin_id: str) -> Path:
    try:
        import tomllib  # novermin
    except ImportError:
        import tomli as tomllib

    folder, version, _ = PLUGINS[plugin_id]
    package = root / folder
    manifest = tomllib.loads((package / "mimir-plugin.toml").read_text(encoding = "utf-8"))
    if (
        manifest.get("id") != plugin_id
        or not _supports(manifest.get("version"), version)
        or manifest.get("artifact") != "plugin.wasm"
        or not (package / "plugin.wasm").is_file()
    ):
        raise ValueError("Invalid Studio plugin package")
    return package


async def prepare(executable: str, env: dict[str, str], bundle: str | None) -> Setup:
    coding_log.next_attempt()
    allow_git = True
    if bundle:
        root = Path(bundle)
        try:
            packages = []
            for plugin_id in (FRONTEND, TERMINAL):
                try:
                    package = await asyncio.to_thread(_development_package, root, plugin_id)
                except (ImportError, OSError, ValueError) as exc:
                    await _failed(f"Checking {plugin_id}", f"{type(exc).__name__}: {exc}")
                    raise
                packages.append(package)
            for package in packages:
                await _run(executable, env, "install", str(package))
        except (ImportError, OSError, ValueError, asyncio.TimeoutError):
            return Setup(
                "incompatible",
                "Code couldn't install its development plugins. Rebuild them with scripts/mimir_dev.py.",
            )
        try:
            git = await asyncio.to_thread(_development_package, root, GIT)
            await _run(executable, env, "install", str(git))
        except (OSError, ValueError, asyncio.TimeoutError):
            # A prior checkout's copy may still appear in the profile's catalog.
            allow_git = False
    try:
        data = await _run(executable, env, "list", "--json")
        command = coding_log.command(executable, "list", "--json")
        try:
            catalog = json.loads(data)
            setup = replace(
                check_catalog(catalog, allow_git = allow_git), versions = _versions(catalog)
            )
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            await _failed(command, f"Its plugin list can't be read ({type(exc).__name__}).")
            raise
        if setup.state != "ready":
            await _failed(command, f"{setup.versions}. {setup.message}")
        return setup
    except FileNotFoundError:
        return Setup("missing", "Studio couldn't find Mimir. Check the coding agent installation.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, asyncio.TimeoutError):
        return Setup(
            "incompatible",
            "Studio couldn't read Mimir's plugin list. Check the coding agent installation.",
        )

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Adds the Windows facts a native llama-server crash report needs to its attempt log."""

from __future__ import annotations

import fnmatch
import json
import ntpath
import os
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping, Optional

_APPLICATION_ERROR_QUERY = (
    "*[System[Provider[@Name='Application Error'] and EventID=1000"
    " and TimeCreated[timediff(@SystemTime) <= 3600000]]]"
)
# Windows Error Reporting writes the event shortly after the process dies.
_EVENT_WAIT_ATTEMPTS = 10
_EVENT_WAIT_INTERVAL_S = 1.0
_WEVTUTIL_TIMEOUT_S = 5.0

# Event 1000 insertion strings, by position: older builds leave them unnamed.
_MODULE_NAME = 3
_MODULE_VERSION = 4
_EXCEPTION_CODE = 6
_FAULT_OFFSET = 7
_PROCESS_ID = 8

_DISPLAY_ADAPTERS_KEY = (
    r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
)
_IMPLICIT_LAYERS_KEY = r"SOFTWARE\Khronos\Vulkan\ImplicitLayers"


def _hex(value: str) -> str:
    # The event stores the exception code and offset as bare hex.
    return value if value.lower().startswith("0x") else f"0x{value}"


def _fault_from_events(xml_text: str, pid: int) -> Optional[str]:
    """The fault line for ``pid`` from ``wevtutil /f:xml`` output, which has no root element."""
    try:
        events = ET.fromstring(f"<Events>{xml_text}</Events>")
    except ET.ParseError:
        return None
    for event in events:
        fields = [node.text or "" for node in event.iter() if node.tag.endswith("}Data")]
        if len(fields) <= _PROCESS_ID:
            continue
        try:
            event_pid = int(fields[_PROCESS_ID], 16)
        except ValueError:
            continue
        if event_pid == pid:
            return (
                f"module={fields[_MODULE_NAME]} version={fields[_MODULE_VERSION]} "
                f"exception={_hex(fields[_EXCEPTION_CODE])} offset={_hex(fields[_FAULT_OFFSET])}"
            )
    return None


def _query_fault(pid: int) -> Optional[str]:
    try:
        result = subprocess.run(
            [
                "wevtutil",
                "qe",
                "Application",
                f"/q:{_APPLICATION_ERROR_QUERY}",
                "/c:20",
                "/rd:true",
                "/f:xml",
            ],
            capture_output = True,
            timeout = _WEVTUTIL_TIMEOUT_S,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _fault_from_events(result.stdout.decode("utf-8", "replace"), pid)


def _wait_for_fault(pid: int) -> Optional[str]:
    for attempt in range(_EVENT_WAIT_ATTEMPTS):
        if attempt:
            time.sleep(_EVENT_WAIT_INTERVAL_S)
        fault = _query_fault(pid)
        if fault is not None:
            return fault
    return None


def _gpu_drivers() -> list[str]:
    import winreg

    # The class key keeps records of removed cards; None (WMI failed) keeps every record.
    try:
        from utils.hardware.hardware import _claim_live_adapter, _windows_live_adapter_names
        live = _windows_live_adapter_names()
    except Exception:
        live = None
    drivers = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_ADAPTERS_KEY) as adapters:
            for index in range(winreg.QueryInfoKey(adapters)[0]):
                try:
                    with winreg.OpenKey(adapters, winreg.EnumKey(adapters, index)) as adapter:
                        name = winreg.QueryValueEx(adapter, "DriverDesc")[0]
                        version = winreg.QueryValueEx(adapter, "DriverVersion")[0]
                except OSError:
                    continue
                if live is not None:
                    claimed = _claim_live_adapter(name, live)
                    if claimed is None:
                        continue
                    del live[claimed]
                drivers.append(f"{name} {version}")
    except OSError:
        pass
    return drivers


def _layer_manifests(env: Mapping[str, str]) -> list[str]:
    import winreg

    def _from_env(var: str) -> list[str]:
        found = []
        for entry in filter(None, (env.get(var) or "").split(os.pathsep)):
            try:
                names = sorted(f for f in os.listdir(entry) if f.lower().endswith(".json"))
            except OSError:
                if os.path.isfile(entry):  # The entry names a manifest itself.
                    found.append(entry)
                continue
            found.extend(os.path.join(entry, f) for f in names)
        return found

    paths = _from_env("VK_ADD_IMPLICIT_LAYER_PATH")
    if env.get("VK_IMPLICIT_LAYER_PATH"):
        # Replaces the registry search, as the loader does.
        return paths + _from_env("VK_IMPLICIT_LAYER_PATH")
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, _IMPLICIT_LAYERS_KEY) as key:
                for index in range(winreg.QueryInfoKey(key)[1]):
                    path, disabled, _ = winreg.EnumValue(key, index)
                    # The Vulkan loader skips any manifest whose value is nonzero.
                    if disabled == 0:
                        paths.append(path)
        except OSError:
            continue
    return paths


def _name_matches(
    name: str,
    filters: str,
    special: tuple = ("~all~",),
) -> bool:
    # The loader's comma-delimited, case-insensitive glob filters.
    name = name.lower()
    patterns = (p.strip().lower() for p in filters.split(","))
    return any(p and (p in special or fnmatch.fnmatchcase(name, p)) for p in patterns)


def _layer_is_active(layer: dict, env: Mapping[str, str]) -> bool:
    # Same precedence as the loader's loader_implicit_layer_is_enabled.
    name = layer.get("name", "")
    if any(var.upper() in env for var in layer.get("disable_environment") or {}):
        return False
    if _name_matches(name, env.get("VK_LOADER_LAYERS_ENABLE", "")):
        return True
    enable = layer.get("enable_environment") or {}
    if any(env.get(var.upper()) != value for var, value in enable.items()):
        return False
    disabled = env.get("VK_LOADER_LAYERS_DISABLE", "")
    if _name_matches(name, disabled, ("~all~", "~implicit~")):
        return _name_matches(name, env.get("VK_LOADER_LAYERS_ALLOW", ""))
    return True


def _implicit_layers(env: Optional[Mapping[str, str]] = None) -> list[str]:
    # Windows env names are case-insensitive.
    env = {k.upper(): v for k, v in (os.environ if env is None else env).items()}
    layers = []
    for path in _layer_manifests(env):
        name = ntpath.basename(path)
        try:
            with open(path, encoding = "utf-8") as manifest:
                data = json.load(manifest)
            entries = data.get("layers") or [data.get("layer") or {}]
            if not any(_layer_is_active(entry, env) for entry in entries):
                name += " (inactive)"
        except (OSError, ValueError, AttributeError, TypeError):
            pass  # Unreadable: listed as registered, since whether it loads is unknown.
        layers.append(name)
    return layers


def _append_details(
    log_path: Path,
    pid: int,
    env: Optional[Mapping[str, str]] = None,
) -> None:
    lines = [
        f"[studio] crash {_wait_for_fault(pid) or 'module=unknown'}",
        f"[studio] gpu drivers: {', '.join(_gpu_drivers()) or 'unknown'}",
        f"[studio] vulkan implicit layers: {', '.join(_implicit_layers(env)) or 'none'}",
    ]
    try:
        with open(log_path, "a", encoding = "utf-8") as log:
            log.write("\n".join(lines) + "\n")
    except OSError:
        pass


def record_crash_details(
    log_path: Path,
    pid: int,
    env: Optional[Mapping[str, str]] = None,
) -> None:
    """Appends the details from a daemon thread, so a CPU fallback never waits on the event log. ``env`` is the crashed launch's environment (default: this process's)."""
    if sys.platform != "win32":
        return
    try:
        threading.Thread(
            target = _append_details,
            args = (log_path, pid, env),
            daemon = True,
            name = "llama-crash-details",
        ).start()
    except RuntimeError:
        pass

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Coding's subagent model and LoRA choices: ``subagents.profiles`` in Mimir's own settings.json.

Mimir reads that file when a chat starts, so a change applies to new chats. Only this key is
written; everything else in the file is kept as it was."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SubagentAdapter(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    name: str = Field(min_length = 1, max_length = 4096)
    scale: float = Field(default = 1.0, ge = -10.0, le = 10.0)

    @field_validator("name")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("adapter name must not be empty")
        return value.strip()


class SubagentProfile(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    model: str | None = Field(default = None, min_length = 1, max_length = 512)
    # None keeps the server's own adapter scales; [] runs the plain base model.
    adapters: list[SubagentAdapter] | None = Field(default = None, max_length = 16)

    @field_validator("adapters", mode = "before")
    @classmethod
    def _bare_names(cls, value):
        # Mimir's file also takes a bare name for scale 1.
        if isinstance(value, list):
            return [{"name": entry} if isinstance(entry, str) else entry for entry in value]
        return value

    @field_validator("adapters")
    @classmethod
    def _unique(cls, value):
        if value is not None and len({adapter.name for adapter in value}) != len(value):
            raise ValueError("an adapter is listed twice")
        return value


class SubagentProfiles(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True)
    profiles: dict[str, SubagentProfile] = Field(default_factory = dict, max_length = 64)

    @field_validator("profiles")
    @classmethod
    def _names(cls, value):
        for name in value:
            if not (0 < len(name) <= 64) or not all(c.islower() or c.isdigit() or c == "-" for c in name):
                raise ValueError(f"subagent name {name!r} must be lowercase kebab-case")
        return value


def settings_path() -> Path:
    configured = os.environ.get("MIMIR_CODING_AGENT_DIR")
    root = Path(configured) if configured else Path.home() / ".mimir" / "agent"
    return root / "settings.json"


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding = "utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def read_profiles(path: Path | None = None) -> SubagentProfiles:
    path = path or settings_path()
    raw = (_read(path).get("subagents") or {}).get("profiles") or {}
    profiles = {}
    for name, entry in raw.items() if isinstance(raw, dict) else ():
        try:
            profiles[name] = SubagentProfile.model_validate(entry)
        except ValueError:
            # Mimir warns about and skips a bad entry; Coding shows the rest.
            continue
    return SubagentProfiles(profiles = profiles)


def write_profiles(profiles: SubagentProfiles, path: Path | None = None) -> SubagentProfiles:
    path = path or settings_path()
    settings = _read(path)
    subagents = settings.get("subagents") if isinstance(settings.get("subagents"), dict) else {}
    subagents["profiles"] = {
        name: profile.model_dump(exclude_none = True) for name, profile in sorted(profiles.profiles.items())
    }
    settings["subagents"] = subagents
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, tmp = tempfile.mkstemp(prefix = ".settings-", suffix = ".json", dir = path.parent)
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump(settings, handle, indent = 2)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok = True)
        raise
    return read_profiles(path)

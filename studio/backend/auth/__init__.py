# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Authentication module for JWT-based auth with SQLite storage."""

# Loaded on first use: authentication brings in FastAPI, which the launcher of each sandboxed Code
# command would otherwise wait for.
_SOURCES = {
    "create_access_token": "authentication",
    "create_refresh_token": "authentication",
    "get_current_subject": "authentication",
    "get_current_subject_allow_password_change": "authentication",
    "hash_password": "hashing",
    "verify_password": "hashing",
}

__all__ = [
    "create_access_token",
    "create_refresh_token",
    "get_current_subject",
    "get_current_subject_allow_password_change",
    "DEFAULT_ADMIN_USERNAME",
    "clear_bootstrap_password",
    "generate_bootstrap_password",
    "get_bootstrap_password",
    "is_initialized",
    "create_initial_user",
    "ensure_default_admin",
    "get_jwt_secret",
    "get_user_and_secret",
    "requires_password_change",
    "save_refresh_token",
    "update_password",
    "verify_refresh_token",
    "revoke_user_refresh_tokens",
    "hash_password",
    "verify_password",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f".{_SOURCES.get(name, 'storage')}", __name__), name)
    globals()[name] = value
    return value

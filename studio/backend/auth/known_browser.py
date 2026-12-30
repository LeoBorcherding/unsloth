# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Marks a browser that signed in before, so strangers' guesses never make it wait.

The mark only picks which limit /login counts against: it signs nobody in.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Optional

from starlette.requests import cookie_parser

from auth import storage

_PREFIX = "unsloth_known_"
_SECRET_KEY = "known_browser_secret"
_VALUE = re.compile(r"([0-9a-f]{32})\.([0-9a-f]{64})")
# Browsers keep no cookie longer.
_MAX_AGE_SECONDS = 400 * 86400
_PATH = "/api/auth/login"


def _cookie_name(account_id: str) -> str:
    # One per account, as several people may share a browser.
    return _PREFIX + hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:12]


def _signature(account_id: str, browser_id: str) -> str:
    secret = storage._read_or_create_app_secret(_SECRET_KEY)
    return hmac.new(
        secret, f"{account_id}:{browser_id}".encode("utf-8"), hashlib.sha256
    ).hexdigest()


def recognise(request, username: Optional[str]) -> Optional[str]:
    """The browser's id if it has signed in to this account before."""
    header = request.headers.get("cookie", "") if request is not None else ""
    if not username or _PREFIX not in header:
        return None
    account = storage.get_account(username)
    if account is None:
        return None
    value = cookie_parser(header).get(_cookie_name(account.account_id), "")
    match = _VALUE.fullmatch(value)
    if match is None:
        return None
    browser_id, signature = match.groups()
    if not hmac.compare_digest(signature, _signature(account.account_id, browser_id)):
        return None
    return browser_id


def remember(request, response, username: str) -> None:
    account = storage.get_account(username)
    if account is None:
        return
    browser_id = secrets.token_hex(16)
    response.set_cookie(
        _cookie_name(account.account_id),
        f"{browser_id}.{_signature(account.account_id, browser_id)}",
        max_age = _MAX_AGE_SECONDS,
        path = _PATH,
        httponly = True,
        samesite = "strict",
        secure = request.url.scheme == "https",
    )

# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Marks a browser that signed in before, so strangers' guesses never make it wait.

The mark only picks which limit /login counts against: it signs nobody in. A new password voids
every mark, or whoever knew the old one could keep a pile of them to guess with.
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
_VALUE = re.compile(r"([0-9a-f]{32})\.([0-9a-f]{64})")
# Browsers keep no cookie longer.
_MAX_AGE_SECONDS = 400 * 86400
_PATH = "/api/auth/login"


def _cookie_name(request, account_id: str) -> str:
    # One per account, as several people may share a browser, and per port, which cookies ignore.
    scope = f"{request.headers.get('host', '')}/{account_id}"
    return _PREFIX + hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]


def _signature(jwt_secret: str, account_id: str, browser_id: str) -> str:
    # A colon never appears in what a JWT signs, so neither can pass for the other.
    message = f"known-browser:{account_id}:{browser_id}"
    return hmac.new(jwt_secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def recognise(request, username: Optional[str]) -> Optional[str]:
    """The browser's id if it signed in to this account since the password last changed."""
    header = request.headers.get("cookie", "") if request is not None else ""
    if not username or _PREFIX not in header:
        return None
    account = storage.get_user_record(username)
    if account is None:
        return None
    account_id = account["account_id"]
    match = _VALUE.fullmatch(cookie_parser(header).get(_cookie_name(request, account_id), ""))
    if match is None:
        return None
    browser_id, signature = match.groups()
    if not hmac.compare_digest(
        signature, _signature(account["jwt_secret"], account_id, browser_id)
    ):
        return None
    return browser_id


def remember(request, response, username: str, jwt_secret: str) -> None:
    """jwt_secret is the one the caller checked a password against, not whatever is stored by now."""
    account = storage.get_account(username)
    if account is None:
        return
    browser_id = secrets.token_hex(16)
    response.set_cookie(
        _cookie_name(request, account.account_id),
        f"{browser_id}.{_signature(jwt_secret, account.account_id, browser_id)}",
        max_age = _MAX_AGE_SECONDS,
        path = _PATH,
        httponly = True,
        samesite = "strict",
        secure = request.url.scheme == "https",
    )

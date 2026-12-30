# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hourly password-guess limits for /login, on top of its per-minute buckets."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque

WINDOW_SECONDS = 3600.0
# One network guessing at one account.
MAX_PER_NETWORK = 10
# Every unfamiliar network together, so rotating addresses buys nothing.
MAX_PER_ACCOUNT = 20
MAX_TRACKED = 8192
MAX_FAMILIAR = 1024

# Not addresses, so neither can collide with a network.
LOCAL = "local"
_ANY_NETWORK = "*"

_lock = threading.Lock()
_guesses: dict[tuple[str, str], deque] = {}
_familiar: OrderedDict[tuple[str, str], None] = OrderedDict()


def reset() -> None:
    with _lock:
        _guesses.clear()
        _familiar.clear()


def _live(key: tuple[str, str], now: float) -> deque:
    stamps = _guesses.get(key)
    if stamps is None:
        return deque()
    while stamps and now - stamps[0] >= WINDOW_SECONDS:
        stamps.popleft()
    if not stamps:
        del _guesses[key]
    return stamps


def _wait(key: tuple[str, str], limit: int, now: float) -> int:
    stamps = _live(key, now)
    if len(stamps) < limit:
        return 0
    return max(1, int(WINDOW_SECONDS - (now - stamps[-limit])))


def _add(key: tuple[str, str], now: float) -> None:
    stamps = _live(key, now)
    if not stamps:
        if len(_guesses) >= MAX_TRACKED:
            # Fewest guesses goes first, so a flood of made-up names cannot reset a real account.
            del _guesses[min(_guesses, key = lambda k: len(_guesses[k]))]
        _guesses[key] = stamps
    stamps.append(now)


def take(key: tuple[str, str]) -> int:
    """Seconds to wait, or 0 after counting this guess. Unknown names count like real ones.

    The host itself and networks that already signed in to the account skip the account-wide
    limit, so a stranger's guesses cannot lock the owner out.
    """
    now = time.monotonic()
    shared = (_ANY_NETWORK, key[1])
    with _lock:
        exempt = key[0] == LOCAL or key in _familiar
        wait = _wait(key, MAX_PER_NETWORK, now)
        if not exempt:
            wait = max(wait, _wait(shared, MAX_PER_ACCOUNT, now))
        if wait:
            return wait
        _add(key, now)
        if not exempt:
            _add(shared, now)
        return 0


def signed_in(key: tuple[str, str]) -> None:
    """Forget this network's guesses and stop holding the account-wide limit against it."""
    shared = (_ANY_NETWORK, key[1])
    with _lock:
        own = _guesses.pop(key, None)
        total = _guesses.get(shared)
        # Give back only this sign-in: earlier misses may have been guesses.
        if own and total and own[-1] in total:
            total.remove(own[-1])
            if not total:
                del _guesses[shared]
        _familiar[key] = None
        _familiar.move_to_end(key)
        if len(_familiar) > MAX_FAMILIAR:
            _familiar.popitem(last = False)

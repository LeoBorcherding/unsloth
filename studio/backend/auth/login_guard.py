# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Growing waits between password guesses for /login, on top of its per-minute buckets."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque

# Misses one network may make on one account before it waits, then the wait after each more.
FREE_MISSES = 5
WAITS_SECONDS = (60, 120, 300, 600, 900, 1800)
# A day without a miss starts over. Nobody is ever locked out for good.
FORGET_SECONDS = 86400.0

# Every unfamiliar network together, so rotating addresses buys nothing.
MAX_PER_ACCOUNT = 20
ACCOUNT_WINDOW_SECONDS = 3600.0

MAX_TRACKED = 8192
MAX_FAMILIAR = 1024
# Names share this many counters, so no flood of made-up names can push a real one out.
ACCOUNT_SLOTS = 8192

# Not addresses, so none can collide with a network.
LOCAL = "local"
UNNAMED_PROXY = "unnamed-proxy"
_BROWSER = "browser:"
_RELAYED = "relayed:"

# A same-host proxy that names no visitor makes them all look alike, or like the host itself, so one
# of them must not block the rest for long.
MAX_SHARED_WAIT = 300

_lock = threading.Lock()
# (network, name) -> (misses, when the last one was)
_misses: dict[tuple[str, str], tuple[int, float]] = {}
# slot -> when unfamiliar networks guessed at a name in it
_strangers: dict[int, deque] = {}
_familiar: OrderedDict[tuple[str, str], None] = OrderedDict()


def reset() -> None:
    with _lock:
        _misses.clear()
        _strangers.clear()
        _familiar.clear()


def browser_key(browser_id: str, name: str) -> tuple[str, str]:
    """Counted per browser, not per address, so a stolen mark gains nothing from rotating them."""
    return (_BROWSER + browser_id, name)


def relayed_key(address: str, name: str) -> tuple[str, str]:
    """For the address an untrusted proxy reports. A made-up one still meets the account limit."""
    return (_RELAYED + address, name)


def _slot(name: str) -> int:
    # str hashes are seeded per process, so nobody can aim two names at one slot.
    return hash(name) % ACCOUNT_SLOTS


def _is_stranger(key: tuple[str, str]) -> bool:
    return key[0] != LOCAL and not key[0].startswith(_BROWSER) and key not in _familiar


def _own_misses(key: tuple[str, str], now: float) -> tuple[int, float]:
    count, last = _misses.get(key, (0, now))
    return (0, now) if now - last >= FORGET_SECONDS else (count, last)


def _own_wait(key: tuple[str, str], now: float) -> float:
    count, last = _own_misses(key, now)
    if count < FREE_MISSES:
        return 0
    wait = WAITS_SECONDS[min(count - FREE_MISSES, len(WAITS_SECONDS) - 1)]
    if key[0] in (LOCAL, UNNAMED_PROXY):
        wait = min(wait, MAX_SHARED_WAIT)
    return wait - (now - last)


def _account_wait(name: str, now: float) -> float:
    stamps = _strangers.get(_slot(name))
    while stamps and now - stamps[0] >= ACCOUNT_WINDOW_SECONDS:
        stamps.popleft()
    if not stamps or len(stamps) < MAX_PER_ACCOUNT:
        return 0
    return ACCOUNT_WINDOW_SECONDS - (now - stamps[0])


def take(key: tuple[str, str]) -> int:
    """Seconds to wait, or 0 after counting this guess. Unknown names count like real ones.

    The host itself, and browsers and networks that already signed in to the account, skip the
    account-wide limit, so a stranger's guesses cannot lock the owner out.
    """
    now = time.monotonic()
    name = key[1]
    with _lock:
        stranger = _is_stranger(key)
        wait = _own_wait(key, now)
        if stranger:
            wait = max(wait, _account_wait(name, now))
        if wait > 0:
            return max(1, int(wait))
        count = _own_misses(key, now)[0]
        if key not in _misses and len(_misses) >= MAX_TRACKED:
            # The account-wide limit still holds for whichever entry this forgets.
            del _misses[min(_misses, key = lambda k: _misses[k][0])]
        _misses[key] = (count + 1, now)
        if stranger:
            _strangers.setdefault(_slot(name), deque()).append(now)
        return 0


def signed_in(key: tuple[str, str]) -> None:
    """Forget this network's misses and stop holding the account-wide limit against it."""
    with _lock:
        _, last = _misses.pop(key, (0, None))
        stamps = _strangers.get(_slot(key[1]))
        # Give back only this sign-in: earlier misses may have been guesses.
        if stamps and last in stamps:
            stamps.remove(last)
        if key[0] in (LOCAL, UNNAMED_PROXY) or key[0].startswith((_BROWSER, _RELAYED)):
            return
        _familiar[key] = None
        _familiar.move_to_end(key)
        if len(_familiar) > MAX_FAMILIAR:
            _familiar.popitem(last = False)

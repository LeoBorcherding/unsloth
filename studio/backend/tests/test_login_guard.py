# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from auth import login_guard, storage
from models.auth import AuthLoginRequest
from routes import auth as auth_routes

PASSWORD = "right-password"
# One loop for every try: on Windows each new loop takes a port, and thousands use them all up.
_LOOP = asyncio.new_event_loop()
_stored_secret = storage.get_jwt_secret


def take(key):
    if wait := login_guard.wait(key):
        return wait
    login_guard.count(key)
    return 0


class _Request:
    def __init__(
        self,
        peer,
        headers = None,
    ):
        self.client = type("Client", (), {"host": peer})()
        self.headers = Headers(headers or {"host": "studio.example.com"})


class _Clock:
    now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    login_guard.reset()
    monkeypatch.setattr(auth_routes, "_LOGIN_BUCKETS", {})
    monkeypatch.setattr(auth_routes, "_LOGIN_IP_BUCKETS", {})
    monkeypatch.setattr(login_guard, "time", clock)
    monkeypatch.setattr(auth_routes, "time", clock)
    monkeypatch.setattr(auth_routes.policy, "installation_is_multi_user", lambda: False)
    monkeypatch.setattr(
        auth_routes,
        "_check_login",
        lambda username, password: ("s", "h", "j", False) if password == PASSWORD else None,
    )

    monkeypatch.setattr(storage, "get_jwt_secret", lambda username: "j")

    async def issue(username, **_kwargs):
        return username

    monkeypatch.setattr(auth_routes, "_issue_tokens_off_loop", issue)
    monkeypatch.setattr(auth_routes, "_user_agent", lambda request: None)
    return clock


def attempt(
    peer,
    password = "wrong",
    username = "unsloth",
    headers = None,
):
    payload = AuthLoginRequest(username = username, password = password)
    try:
        _LOOP.run_until_complete(auth_routes.login(payload, _Request(peer, headers)))
    except HTTPException as exc:
        return exc.status_code
    return 200


def guesses_checked(
    clock,
    peers,
    hours = 1,
    username = "unsloth",
):
    """How many passwords really get compared when every peer guesses as fast as it may."""
    checked = 0
    for _ in range(int(hours * 60)):
        for peer in peers:
            while attempt(peer, username = username) == 401:
                checked += 1
        clock.now += 61
    return checked


def test_each_miss_past_the_fifth_makes_one_network_wait_longer(clock):
    waits = []
    for _ in range(login_guard.FREE_MISSES + 8):
        while (wait := take(("203.0.113.1", "unsloth"))) > 0:
            waits.append(wait)
            clock.now += wait
    assert waits == [60, 120, 300, 600, 900, 1800, 1800, 1800]


def test_four_typos_cost_nothing_and_signing_in_starts_over(clock):
    for _ in range(3):
        for _ in range(login_guard.FREE_MISSES - 1):
            assert attempt("203.0.113.1") == 401
        assert attempt("203.0.113.1", PASSWORD) == 200


def test_a_day_without_a_miss_starts_over(clock):
    guesses_checked(clock, ["203.0.113.1"], hours = 2)
    assert attempt("203.0.113.1", PASSWORD) == 429
    clock.now += login_guard.FORGET_SECONDS
    assert guesses_checked(clock, ["203.0.113.1"], hours = 0.02) == login_guard.FREE_MISSES


def test_rotating_addresses_shares_one_budget_per_account(clock):
    peers = [f"203.0.113.{i}" for i in range(50)]
    assert guesses_checked(clock, peers, hours = 0.9) == login_guard.MAX_PER_ACCOUNT


def test_a_made_up_name_is_throttled_like_a_real_one(clock):
    peers = [f"203.0.113.{i}" for i in range(50)]
    assert (
        guesses_checked(clock, peers, hours = 0.9, username = "nobody") == login_guard.MAX_PER_ACCOUNT
    )


def test_the_budget_comes_back_after_an_hour(clock):
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert attempt("198.51.100.9", PASSWORD) == 429
    clock.now += login_guard.ACCOUNT_WINDOW_SECONDS
    assert attempt("198.51.100.9", PASSWORD) == 200


def test_an_ipv6_customer_cannot_rotate_inside_its_64(clock):
    peers = [f"2001:db8:0:1::{i:x}" for i in range(1, 40)]
    alone = guesses_checked(clock, peers[:1], hours = 0.9, username = "other")
    assert guesses_checked(clock, peers, hours = 0.9) == alone < login_guard.MAX_PER_ACCOUNT
    assert auth_routes._client_network(_Request("::ffff:203.0.113.7")) == "203.0.113.7"
    assert auth_routes._client_network(_Request("::ffff:203.0.113.8")) == "203.0.113.8"


def test_strangers_cannot_lock_out_a_network_that_signed_in_before(clock):
    assert attempt("198.51.100.9", PASSWORD) == 200
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert attempt("192.0.2.1", PASSWORD) == 429
    assert attempt("198.51.100.9", PASSWORD) == 200
    # Familiar with that account only.
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2, username = "alice")
    assert attempt("198.51.100.9", PASSWORD, username = "alice") == 429


def test_a_familiar_network_still_has_its_own_limit(clock):
    assert attempt("198.51.100.9", PASSWORD) == 200
    assert guesses_checked(clock, ["198.51.100.9"], hours = 0.9) <= login_guard.FREE_MISSES + 6


def test_strangers_cannot_lock_out_the_host_directly_or_through_a_relay(clock):
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    relayed = {"host": "127.0.0.1:8888", "x-forwarded-for": "203.0.113.5"}
    for _ in range(30):
        attempt("127.0.0.1", headers = relayed)
        clock.now += 61
    assert attempt("127.0.0.1", PASSWORD, headers = relayed) == 429
    assert attempt("127.0.0.1", PASSWORD, headers = {"host": "127.0.0.1:8888"}) == 200


def through_proxy(visitor):
    return {"host": "studio.example.com", "x-forwarded-for": visitor}


def test_behind_an_untrusted_proxy_one_visitor_does_not_make_the_others_wait(clock):
    for _ in range(120):
        attempt("127.0.0.1", headers = through_proxy("203.0.113.5"))
        clock.now += 61
    assert attempt("127.0.0.1", PASSWORD, headers = through_proxy("203.0.113.5")) == 429
    assert attempt("127.0.0.1", PASSWORD, headers = through_proxy("198.51.100.9")) == 200


def test_made_up_proxy_addresses_still_share_the_account_budget(clock):
    checked = 0
    for i in range(55 * 5):
        checked += attempt("127.0.0.1", headers = through_proxy(f"10.0.{i // 250}.{i % 250}")) == 401
        clock.now += 12
    assert checked == login_guard.MAX_PER_ACCOUNT


@pytest.mark.parametrize(
    "named",
    [
        lambda i: {"x-real-ip": f"203.0.113.{i}"},
        # Whatever the visitor sent comes first; the proxy adds the real address last.
        lambda i: {"x-forwarded-for": f"192.0.2.1, 203.0.113.{i}"},
    ],
)
def test_the_address_the_proxy_itself_adds_tells_visitors_apart(clock, named):
    for i in (5, 9):
        attempt("127.0.0.1", headers = {"host": "studio.example.com", **named(i)})
    assert login_guard._misses.keys() == {
        login_guard.relayed_key(f"203.0.113.{i}", "unsloth") for i in (5, 9)
    }


def test_only_a_same_host_proxy_can_name_a_visitor(clock):
    for i in range(login_guard.FREE_MISSES + 1):
        attempt("203.0.113.1", headers = through_proxy(f"10.0.0.{i}"))
        clock.now += 13
    assert login_guard._misses.keys() == {("203.0.113.1", "unsloth")}


def test_a_proxy_that_adds_no_headers_never_makes_the_host_wait_long(clock):
    waits = []
    for _ in range(login_guard.FREE_MISSES + 6):
        while (wait := take((login_guard.LOCAL, "unsloth"))) > 0:
            waits.append(wait)
            clock.now += wait
    assert waits == [60, 120, 300, 300, 300, 300]


@pytest.mark.parametrize("host", ["studio.example.com", "127.0.0.1:8888"])
def test_one_visitor_of_a_proxy_that_names_nobody_never_blocks_the_rest_for_long(clock, host):
    longest = blocked_since = 0
    for _ in range(2 * 360):
        if attempt("127.0.0.1", headers = {"host": host}) == 429:
            blocked_since = blocked_since or clock.now
            longest = max(longest, clock.now - blocked_since)
        else:
            blocked_since = 0
        clock.now += 10
    assert 240 <= longest <= login_guard.MAX_SHARED_WAIT


def test_signing_in_through_a_proxy_that_names_nobody_vouches_for_no_other_visitor(clock):
    assert attempt("127.0.0.1", PASSWORD) == 200
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert attempt("127.0.0.1", PASSWORD) == 429


def test_signing_in_often_never_uses_up_the_account_budget(clock):
    for i in range(login_guard.MAX_PER_ACCOUNT * 2):
        assert attempt(f"198.51.100.{i}", PASSWORD) == 200
    assert attempt("192.0.2.1", PASSWORD) == 200


def test_overlapping_sign_ins_never_use_up_the_account_budget(clock, monkeypatch):
    async def together():
        payload = AuthLoginRequest(username = "unsloth", password = PASSWORD)
        request = _Request("127.0.0.1", through_proxy("198.51.100.9"))
        await asyncio.gather(*(auth_routes.login(payload, request) for _ in range(3)))

    for _ in range(login_guard.MAX_PER_ACCOUNT):
        _LOOP.run_until_complete(together())
    assert not any(login_guard._strangers.values())
    assert attempt("192.0.2.1", PASSWORD) == 200


def test_a_full_table_never_ends_the_waits_of_a_key_without_an_account_limit(clock, monkeypatch):
    monkeypatch.setattr(login_guard, "MAX_TRACKED", 20)
    for i in range(20):
        for _ in range(3):
            take((login_guard.LOCAL, f"old-{i}"))
    checked = 0
    for i in range(login_guard.FREE_MISSES * 3):
        checked += take((login_guard.LOCAL, "unsloth")) == 0
        take((login_guard.LOCAL, f"junk-{i}"))
    assert checked == login_guard.FREE_MISSES
    assert len(login_guard._misses) <= 20


def test_what_is_dropped_from_a_full_table_is_what_was_used_longest_ago(clock, monkeypatch):
    monkeypatch.setattr(login_guard, "MAX_TRACKED", 3)
    monkeypatch.setattr(login_guard, "MAX_FAMILIAR", 3)
    for name in ("target", "a", "b", "target", "c"):
        login_guard.count((login_guard.LOCAL, name))
        login_guard.signed_in((f"network-{name}", name), None, "j")
    assert [name for _, name in login_guard._misses] == ["b", "target", "c"]
    assert [name for _, name in login_guard._familiar] == ["b", "target", "c"]


def test_a_wait_is_never_told_shorter_than_it_is(clock):
    for _ in range(login_guard.FREE_MISSES + 2):
        clock.now += login_guard.wait(("203.0.113.1", "unsloth"))
        login_guard.count(("203.0.113.1", "unsloth"))
    clock.now += 120.5
    assert login_guard.wait(("203.0.113.1", "unsloth")) == 180
    clock.now += 0.6
    with pytest.raises(HTTPException) as exc:
        _LOOP.run_until_complete(
            auth_routes.login(
                AuthLoginRequest(username = "unsloth", password = "x"), _Request("203.0.113.1")
            )
        )
    assert exc.value.headers["Retry-After"] == "179"
    assert exc.value.detail.endswith("in 3 minutes.")


def test_a_flood_of_names_stays_bounded_and_keeps_the_target_counted(clock, monkeypatch):
    monkeypatch.setattr(login_guard, "MAX_TRACKED", 20)
    monkeypatch.setattr(login_guard, "MAX_FAMILIAR", 5)
    monkeypatch.setattr(login_guard, "ACCOUNT_SLOTS", 50)
    for i in range(login_guard.MAX_PER_ACCOUNT):
        assert take((f"203.0.113.{i}", "unsloth")) == 0
    # Every made-up name guessed at as often as the target.
    for i in range(300):
        for peer in range(login_guard.MAX_PER_ACCOUNT):
            take((f"192.0.{i}.{peer}", f"junk-{i}"))
        login_guard.signed_in((f"198.51.100.{i}", f"name-{i}"), None, "j")
    assert len(login_guard._misses) <= 20 and len(login_guard._strangers) <= 50
    assert len(login_guard._familiar) <= 5
    assert take(("192.0.2.250", "unsloth")) > 0


def test_a_long_wait_is_told_in_minutes(clock):
    guesses_checked(clock, ["203.0.113.1"], hours = 0.2)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            auth_routes.login(
                AuthLoginRequest(username = "unsloth", password = "x"), _Request("203.0.113.1")
            )
        )
    assert exc.value.detail.endswith("minutes.")
    assert int(exc.value.headers["Retry-After"]) > 120


def test_the_wait_told_is_the_whole_wait(clock):
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.02)
    # This address has also used up its minute.
    for i in range(auth_routes._LOGIN_MAX_FAILS):
        assert attempt("198.51.100.9", username = f"other-{i}") == 401
        auth_routes._record_login_failure(("198.51.100.9", "unsloth"))
    with pytest.raises(HTTPException) as exc:
        _LOOP.run_until_complete(
            auth_routes.login(
                AuthLoginRequest(username = "unsloth", password = PASSWORD),
                _Request("198.51.100.9"),
            )
        )
    told = int(exc.value.headers["Retry-After"])
    assert told > 3000
    clock.now += told
    assert attempt("198.51.100.9", PASSWORD) == 200


@pytest.fixture
def installation(clock, tmp_path, monkeypatch):
    import secrets

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    for name in ("unsloth", "alice"):
        storage.create_initial_user(name, PASSWORD, secrets.token_urlsafe(64))
    monkeypatch.setattr(storage, "get_jwt_secret", _stored_secret)
    monkeypatch.setattr(
        auth_routes,
        "_check_login",
        lambda name, password: (
            ("s", "h", _stored_secret(name), False) if password == PASSWORD else None
        ),
    )
    monkeypatch.setattr(auth_routes.policy, "installation_is_multi_user", lambda: True)

    async def issue(username, **_kwargs):
        return {
            "access_token": "a",
            "refresh_token": "r",
            "token_type": "bearer",
            "must_change_password": False,
        }

    monkeypatch.setattr(auth_routes, "_issue_tokens_off_loop", issue)
    app = FastAPI()
    app.include_router(auth_routes.router, prefix = "/api/auth")

    def browser(
        peer,
        cookies = None,
        base_url = "https://studio.example.com",
    ):
        return TestClient(app, client = (peer, 5000), base_url = base_url, cookies = cookies)

    return browser


def sign_in(
    browser,
    password = PASSWORD,
    username = "unsloth",
):
    return browser.post("/api/auth/login", json = {"username": username, "password": password})


def test_a_browser_that_signed_in_before_gets_in_from_a_new_address_during_an_attack(
    clock, installation
):
    first = sign_in(installation("198.51.100.9"))
    assert first.status_code == 200
    cookie = first.headers["set-cookie"].lower()
    for flag in ("httponly", "samesite=strict", "secure", "path=/api/auth/login"):
        assert flag in cookie
    # A restart forgets the addresses, and the browser is somewhere else by then.
    login_guard.reset()
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert sign_in(installation("192.0.2.1")).status_code == 429
    assert sign_in(installation("192.0.2.2", first.cookies)).status_code == 200


def test_a_stolen_browser_mark_still_waits_and_covers_one_account(clock, installation):
    mark = sign_in(installation("198.51.100.9")).cookies
    codes = [sign_in(installation(f"192.0.2.{i}", mark), "wrong").status_code for i in range(30)]
    assert codes == [401] * login_guard.FREE_MISSES + [429] * (30 - login_guard.FREE_MISSES)
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2, username = "alice")
    assert sign_in(installation("192.0.2.77", mark), username = "alice").status_code == 429


def test_a_new_password_voids_every_mark_and_familiar_address(clock, installation):
    marks = [sign_in(installation("198.51.100.9")).cookies for _ in range(4)]
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert sign_in(installation("192.0.2.1", marks[0])).status_code == 200
    assert sign_in(installation("198.51.100.9")).status_code == 200
    storage.update_password("unsloth", "another-password")
    for mark in marks:
        assert sign_in(installation("192.0.2.2", mark), "guess").status_code == 429
    assert sign_in(installation("198.51.100.9"), "guess").status_code == 429


def test_a_name_in_other_capitals_does_not_make_the_owners_network_a_stranger(
    clock, installation, monkeypatch
):
    monkeypatch.setattr(auth_routes.policy, "installation_is_multi_user", lambda: False)
    assert sign_in(installation("198.51.100.9")).status_code == 200
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    sign_in(installation("198.51.100.9"), "wrong", username = "Unsloth")
    assert sign_in(installation("198.51.100.9")).status_code == 200


def test_the_browser_that_changes_the_password_stays_known(clock, installation, monkeypatch):
    browser = installation("198.51.100.9")
    overrides = browser.app.dependency_overrides
    overrides[auth_routes.get_current_subject_allow_password_change] = lambda: "unsloth"
    overrides[auth_routes.authenticated_via_desktop_jwt] = lambda: False
    overrides[auth_routes.authenticated_without_credential] = lambda: False
    assert sign_in(browser).status_code == 200
    old_mark = dict(browser.cookies)
    changed = browser.post(
        "/api/auth/change-password",
        json = {"current_password": PASSWORD, "new_password": "another-password"},
    )
    assert changed.status_code == 200, changed.text
    login_guard.reset()
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert sign_in(installation("192.0.2.1", old_mark)).status_code == 429
    assert sign_in(installation("192.0.2.1", dict(browser.cookies))).status_code == 200


def test_two_installations_on_one_host_name_keep_their_own_marks(clock, installation):
    names = {
        name
        for port in (8888, 8889)
        for name in sign_in(
            installation("198.51.100.9", base_url = f"http://studio.example.com:{port}")
        ).cookies
    }
    assert len(names) == 2


def test_strangers_behind_the_same_proxy_never_make_a_known_browser_or_the_host_wait(
    clock, installation
):
    mark = sign_in(installation("198.51.100.9")).cookies
    codes = [attempt("127.0.0.1", headers = through_proxy("203.0.113.5")) for _ in range(6)]
    assert codes == [401] * 5 + [429]
    assert sign_in(installation("127.0.0.1")).status_code == 429
    assert sign_in(installation("127.0.0.1", mark)).status_code == 200
    host = installation("127.0.0.1", base_url = "http://127.0.0.1:8888")
    assert sign_in(host).status_code == 200


def test_a_flood_of_names_through_one_proxy_never_makes_a_known_browser_or_the_host_wait(
    clock, installation
):
    mark = sign_in(installation("198.51.100.9")).cookies
    for i in range(40):
        attempt("127.0.0.1", username = f"name{i}", headers = through_proxy(f"203.0.113.{i}"))
    assert sign_in(installation("127.0.0.1")).status_code == 429
    assert sign_in(installation("127.0.0.1", mark)).status_code == 200
    host = installation("127.0.0.1", base_url = "http://127.0.0.1:8888")
    assert sign_in(host).status_code == 200


@pytest.mark.parametrize("change", ["signature", "browser", "garbage"])
def test_a_forged_browser_mark_is_ignored(clock, installation, change):
    ((name, value),) = sign_in(installation("198.51.100.9")).cookies.items()
    browser_id, signature = value.split(".")
    forged = {
        "signature": f"{browser_id}.{'0' * 64}",
        "browser": f"{'0' * 32}.{signature}",
        "garbage": "x",
    }[change]
    guesses_checked(clock, [f"203.0.113.{i}" for i in range(50)], hours = 0.2)
    assert sign_in(installation("192.0.2.1", {name: forged})).status_code == 429

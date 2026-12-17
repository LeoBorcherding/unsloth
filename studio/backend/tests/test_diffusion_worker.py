# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch image generation behind a process boundary: spawn, calls, cancel, crash, shutdown."""

import os
import sys
import textwrap
import threading
import time
import pytest

from core.inference.diffusion_conditioning import LocalizedEdit
from core.inference.diffusion_worker import (
    DiffusionWorkerBackend,
    DiffusionWorkerClient,
    DiffusionWorkerCrashed,
)
from core.inference.generation_ticket import GenerationTicket, generation_ticket
from utils.account_context import AccountContext, bind_account, reset_account

_FAKE = textwrap.dedent(
    """
    import contextlib
    import os
    import sys
    import threading
    import time
    import types

    from core.inference.generation_ticket import bind_generation_cancel
    from utils.account_context import current_account_id


    class Unpicklable(Exception):
        def __init__(self, a, b):
            super().__init__(f"{a}/{b}")


    class Holder:
        def __init__(self):
            self.lock = threading.Lock()
            self.placed_ordinal = 1


    class Slotted:
        # Neither picklable nor weakrefable, like some engine state.
        __slots__ = ("lock",)

        def __init__(self):
            self.lock = threading.Lock()


    class Fake:
        def __init__(self):
            self._state = Holder()
            self._active_generate_account = None
            self._gen_cancel = None
            self.unloads = 0
            self.transition = False
            self.waiters = {}
            self._load_token = None
            self._loading = None
            self._generate_lock = threading.Lock()
            self._lock = threading.Lock()
            self._slotted = Slotted()
            self.listeners = []
            self.turns = 0
            self.slot_turns = []
            self.riders = {}
            self._thing = Holder()

        @property
        def is_loaded(self):
            return True

        def status(self):
            return {"loaded": True, "pid": os.getpid(), "executable": sys.executable}

        def echo(self, *args, **kwargs):
            return args, kwargs

        def boom(self):
            raise ValueError("bad request")

        def odd(self):
            raise Unpicklable(1, 2)

        def crash(self):
            sys.stderr.write("worker fell over\\n")
            sys.stderr.flush()
            os._exit(3)

        def lend_text_encoder_vram(self, reason, at_least_mib=0, need_mib=None):
            return 512 if need_mib is None else need_mib

        def loading_repo_ids(self):
            return ["repo-a"]

        def swap_state(self):
            self._state = Holder()

        def generate(self, *, steps=200, sampler=None, shift=None, context=False, **_):
            if context:
                return self.generate_context()
            if steps == 0:
                from core.inference import diffusion_bg_compile as bg

                return {"flags": bg.render_flags(), "eager": bg.eager_forced()}
            cancel = threading.Event()
            bind_generation_cancel(cancel)
            self._gen_cancel = cancel
            self._active_generate_account = current_account_id()
            try:
                for step in range(steps):
                    if cancel.wait(0.01):
                        raise RuntimeError("Generation cancelled.")
                return {"images": ["ok"], "account": current_account_id()}
            finally:
                self._active_generate_account = None
                self._gen_cancel = None

        def cancel_generate(self, expected_account=None):
            cancel = self._gen_cancel
            if cancel is not None:
                cancel.set()
                return True
            # Mirrors DiffusionBackend: during a load or unload, Stop signals the caller's queued waiters.
            if not self.transition:
                return False
            picked = [
                waiter
                for waiter, owner in list(self.waiters.items())
                if expected_account is None or owner == expected_account
            ]
            for waiter in picked:
                waiter.set()
            return bool(picked)

        @contextlib.contextmanager
        def generation_waiter(self, cancel):
            self.waiters[cancel] = current_account_id()
            try:
                yield
            finally:
                self.waiters.pop(cancel, None)

        @contextlib.contextmanager
        def generation_rider(self, cancel):
            self.riders[cancel] = current_account_id()
            try:
                yield
            finally:
                self.riders.pop(cancel, None)

        def stop_riders(self):
            for cancel in list(self.riders):
                cancel.set()
            return len(self.riders)

        def renew_thing(self):
            self._thing = None
            self._thing = Holder()

        def set_transition(self, value):
            self.transition = value

        def waiter_count(self):
            return len(self.waiters)

        def start_load(self, token):
            self._load_token = token
            self._loading = types.SimpleNamespace(error=None)

        def fail_load(self):
            self._loading.error = "failed"

        def finish_load(self):
            self._loading = None
            self._state = Holder()

        def begin_load(self, *, on_load_ready=None, fail=False):
            def publish():
                time.sleep(0.05)
                if on_load_ready is not None and not fail:
                    on_load_ready("family-x")

            threading.Thread(target=publish).start()
            return True

        def add_slot_listener(self, listener):
            self.listeners.append(listener)

            def remove():
                self.listeners.remove(listener)

            return remove

        def notify_slot(self):
            for listener in list(self.listeners):
                listener()
            return len(self.listeners)

        def idle_batch_race(self, plan, *, abort):
            return {"plan": plan, "aborted": abort()}

        def swap_slotted(self):
            self._slotted = Slotted()

        def try_state(self):
            if not self._lock.acquire(blocking=False):
                return False
            self._lock.release()
            return True

        def try_render(self):
            if not self._generate_lock.acquire(blocking=False):
                return False
            self._generate_lock.release()
            return True

        @contextlib.contextmanager
        def jump_slot_queue(self):
            self.turns += 1
            try:
                yield
            finally:
                self.turns -= 1

        def turn_count(self):
            return self.turns

        def reserve_slot_turn(self):
            turn = object()
            self.slot_turns.append(turn)
            return turn

        def slot_turn_ready(self, turn):
            return not self.slot_turns or self.slot_turns[0] is turn or turn not in self.slot_turns

        def release_slot_turn(self, turn):
            if turn in self.slot_turns:
                self.slot_turns.remove(turn)

        def slot_turn_count(self):
            return len(self.slot_turns)

        def generate_context(self):
            from core.inference import diffusion

            turn = diffusion._RESERVED_SLOT_TURN.get()
            return {
                "is_queued_turn": turn is not None and turn in self.slot_turns,
                "follow_up": diffusion._SLOT_FOLLOW_UP.get(),
            }

        def unload(self, only_if=None, **kwargs):
            if only_if is not None and not only_if():
                return None
            self.unloads += 1
            return {"unloads": self.unloads, **kwargs}


    def make():
        return Fake()
    """
)


@pytest.fixture
def fake_dir(tmp_path):
    (tmp_path / "fake_diffusion_target.py").write_text(_FAKE)
    return tmp_path


def _client(fake_dir, **kwargs):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(fake_dir)
    return DiffusionWorkerClient(target = "fake_diffusion_target:make", env = env, **kwargs)


@pytest.fixture
def backend(fake_dir):
    proxy = DiffusionWorkerBackend(_client(fake_dir))
    yield proxy
    proxy.shutdown()


def _wait_dead(pid, timeout = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_calls_run_in_a_separate_process(backend):
    status = backend.status()
    assert status["loaded"] is True
    assert status["pid"] != os.getpid()
    assert backend.is_loaded is True


def test_worker_uses_the_given_python(fake_dir, tmp_path):
    if sys.platform == "win32":
        pytest.skip("symlinked interpreter")
    link = tmp_path / "other-venv-python"
    link.symlink_to(sys.executable)
    proxy = DiffusionWorkerBackend(_client(fake_dir, python_executable = str(link)))
    try:
        assert proxy.status()["executable"] == str(link)
    finally:
        proxy.shutdown()


def test_arguments_and_results_cross_the_boundary(backend):
    from PIL import Image

    image = Image.new("RGB", (8, 4), (10, 20, 30))
    edit = LocalizedEdit(mode = "mask", image = "abc")
    args, kwargs = backend.echo(image, localized_edit = edit)
    assert args[0].size == (8, 4) and args[0].getpixel((0, 0)) == (10, 20, 30)
    assert kwargs["localized_edit"] == edit


class _OnlyHere:
    pass


def test_an_argument_the_worker_cannot_import_fails_only_that_call(backend):
    pid = backend.status()["pid"]
    with pytest.raises(Exception, match = "No module named|_OnlyHere"):
        backend.echo(_OnlyHere())
    with pytest.raises(Exception):
        backend.echo(lambda: None)
    assert backend.status()["pid"] == pid


def test_backend_errors_keep_their_type(backend):
    with pytest.raises(ValueError, match = "bad request"):
        backend.boom()
    # One the server cannot rebuild still surfaces with its name and message.
    with pytest.raises(RuntimeError, match = "Unpicklable: 1/2"):
        backend.odd()


def test_live_state_comes_back_as_a_stable_reference(backend):
    first = backend._state
    assert first and backend._state is first
    backend.swap_state()
    assert backend._state is not first


def test_forwarded_methods_keep_the_backend_signature(backend):
    import inspect

    # routes/inference.py offers sampler, shift and friends only when the engine's signature names them.
    params = inspect.signature(backend.generate).parameters
    assert {"steps", "sampler", "shift"} <= set(params)
    assert params["steps"].default == 200
    assert list(inspect.signature(backend.cancel_generate).parameters) == ["expected_account"]


def test_generation_runs_as_the_calling_account(backend):
    token = bind_account(AccountContext("acct-7", "seven"))
    try:
        result = backend.generate(steps = 1)
    finally:
        reset_account(token)
    assert result == {"images": ["ok"], "account": "acct-7"}


def test_detailer_render_flags_reach_the_worker(backend):
    from core.inference import diffusion_bg_compile

    assert backend.generate(steps = 0) == {"flags": {}, "eager": False}
    with diffusion_bg_compile.auxiliary_pass():
        inside = backend.generate(steps = 0)
    assert inside == {
        "flags": {"force_eager": True, "no_record": True, "auxiliary": True},
        "eager": True,
    }
    assert backend.generate(steps = 0) == {"flags": {}, "eager": False}


def _start_generate(backend, ticket = None):
    out = {}

    def run():
        try:
            if ticket is None:
                out["result"] = backend.generate(steps = 2000)
            else:
                with generation_ticket(ticket):
                    out["result"] = backend.generate(steps = 2000)
        except BaseException as exc:  # noqa: BLE001
            out["error"] = exc

    thread = threading.Thread(target = run)
    thread.start()
    deadline = time.monotonic() + 10
    while not backend.generation_in_flight() and time.monotonic() < deadline:
        time.sleep(0.01)
    while backend._active_generate_account is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return thread, out


def test_stop_ticket_cancels_the_generation_in_the_worker(backend):
    ticket = GenerationTicket()
    thread, out = _start_generate(backend, ticket)
    assert backend.generation_holder() is not None
    ticket.stop()
    thread.join(10)
    assert not thread.is_alive()
    assert "cancelled" in str(out.get("error"))
    assert not backend.generation_in_flight()
    assert backend.generation_holder() is None


def test_cancel_generate_reaches_the_worker(backend):
    thread, out = _start_generate(backend)
    assert backend.cancel_generate() is True
    thread.join(10)
    assert "cancelled" in str(out.get("error"))


def test_stop_during_a_transition_reaches_a_queued_waiter(backend):
    stopped = threading.Event()
    with backend.generation_waiter(stopped):
        assert backend.waiter_count() == 1
        backend.set_transition(True)
        assert backend.cancel_generate() is True
        assert stopped.wait(5)
    deadline = time.monotonic() + 5
    while backend.waiter_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert backend.waiter_count() == 0


def test_leaving_a_waiter_unregisters_it_without_signalling(backend):
    stopped = threading.Event()
    with backend.generation_waiter(stopped):
        pass
    deadline = time.monotonic() + 5
    while backend.waiter_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert backend.waiter_count() == 0
    backend.set_transition(True)
    assert backend.cancel_generate() is False
    assert not stopped.is_set()


def test_crash_fails_the_call_and_the_next_call_respawns(backend):
    first_pid = backend.status()["pid"]
    thread, out = _start_generate(backend)
    with pytest.raises(DiffusionWorkerCrashed, match = "exit code 3") as info:
        backend.crash()
    assert "worker fell over" in str(info.value)
    thread.join(10)
    assert isinstance(out.get("error"), DiffusionWorkerCrashed)
    assert not backend.generation_in_flight()
    assert backend.status()["pid"] != first_pid


def _respawn(backend):
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    backend.status()


def test_a_dead_workers_turn_reads_as_absent_in_the_new_one(backend):
    stale = backend.reserve_slot_turn()
    _respawn(backend)
    fresh = backend.reserve_slot_turn()
    assert fresh is not stale
    # The new worker's queue holds only ``fresh``; the dead one's turn is not in it.
    assert backend.slot_turn_ready(stale) is True
    assert backend.slot_turn_ready(fresh) is True
    backend.release_slot_turn(stale)
    assert backend.slot_turn_count() == 1


def test_a_dead_workers_ref_never_reads_as_the_new_ones(backend):
    stale = backend._thing
    _respawn(backend)
    assert backend._thing is not stale
    assert backend._thing is backend._thing


def test_a_refs_attributes_are_read_from_that_object_in_the_worker(backend):
    state = backend._state
    assert state.placed_ordinal == 1
    assert getattr(state, "missing", None) is None
    assert state.lock and state.lock is state.lock
    backend.swap_state()
    # The old state died in the worker: nothing to read, rather than the new state's value.
    assert getattr(state, "placed_ordinal", None) is None
    assert backend._state.placed_ordinal == 1


def test_a_dead_workers_ref_reads_no_attributes(backend):
    stale = backend._state
    _respawn(backend)
    assert getattr(stale, "placed_ordinal", None) is None
    assert backend._state.placed_ordinal == 1


def test_a_dead_workers_remover_does_nothing(backend):
    remove = backend.add_slot_listener(lambda: None)
    _respawn(backend)
    backend.add_slot_listener(lambda: None)
    assert remove() is None
    assert backend.notify_slot() == 1


def test_a_remover_after_a_crash_starts_no_worker(backend):
    remove = backend.add_slot_listener(lambda: None)
    generation = backend._client.generation
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    # Not respawned yet: the remover must neither start a worker nor fail the cleanup it runs in.
    assert remove() is None
    assert backend._client.generation == generation


def test_shutdown_kills_the_worker_and_fails_waiting_calls(backend):
    pid = backend.status()["pid"]
    thread, out = _start_generate(backend)
    backend.shutdown()
    thread.join(10)
    assert isinstance(out.get("error"), DiffusionWorkerCrashed)
    assert _wait_dead(pid)


def test_worker_exits_when_the_server_goes_away(fake_dir):
    client = _client(fake_dir)
    pid = client.call("status")["pid"]
    # The server dying closes the pipe; the worker must not outlive it.
    client._session.proc.stdin.close()
    assert _wait_dead(pid)


def test_unload_guard_is_checked_before_crossing(backend):
    assert backend.unload(only_if = lambda: False) is None
    assert backend.unload(only_if = lambda: True, expected_account = "a")["unloads"] == 1


def test_account_scoped_stop_reaches_only_that_accounts_waiter(backend):
    stopped = threading.Event()
    token = bind_account(AccountContext("acct-7", "seven"))
    try:
        with backend.generation_waiter(stopped):
            deadline = time.monotonic() + 5
            while not backend.waiter_count() and time.monotonic() < deadline:
                time.sleep(0.02)
            backend.set_transition(True)
            assert backend.cancel_generate(expected_account = "acct-8") is False
            assert not stopped.is_set()
            assert backend.cancel_generate(expected_account = "acct-7") is True
            assert stopped.wait(5)
    finally:
        reset_account(token)


def _named(backend, epoch):
    from core.inference.media_load_ids import _weak

    prior = _weak(backend._state)
    guard = lambda: True  # noqa: E731 - the server's check already passed; the child decides
    guard.recheck = ("named", epoch, prior)
    return guard


def test_unload_guard_is_rerun_in_the_worker_after_a_failed_load(backend):
    backend.start_load("t1")
    guard = _named(backend, "t1")
    # The named load fails between the server's check and the child's unload.
    backend.fail_load()
    assert backend.unload(only_if = guard) is None
    assert backend.unloads == 0


def test_unload_guard_in_the_worker_still_unloads_a_named_load(backend):
    backend.start_load("t1")
    guard = _named(backend, "t1")
    assert backend.unload(only_if = guard)["unloads"] == 1
    backend.finish_load()
    assert backend.unload(only_if = guard)["unloads"] == 2


def test_resident_guard_in_the_worker_skips_a_replaced_model(backend):
    from core.inference.media_load_ids import _weak

    guard = lambda: True  # noqa: E731
    guard.recheck = ("resident", _weak(backend._state))
    backend.swap_state()
    assert backend.unload(only_if = guard) is None
    guard.recheck = ("resident", _weak(backend._state))
    assert backend.unload(only_if = guard)["unloads"] == 1


def test_still_named_guards_say_what_they_check():
    from types import SimpleNamespace

    from core.inference.media_load_ids import _still_named

    record = SimpleNamespace(epoch = "t1", prior = lambda: None)
    assert _still_named(record, None, SimpleNamespace()).recheck[:2] == ("named", "t1")
    resident = lambda: None  # noqa: E731
    assert _still_named(None, (None, None, resident), SimpleNamespace()).recheck == (
        "resident",
        resident,
    )


def _until(check, timeout = 5.0):
    deadline = time.monotonic() + timeout
    while not check() and time.monotonic() < deadline:
        time.sleep(0.02)
    return check()


def test_a_load_callback_runs_in_the_server_and_is_then_dropped(backend):
    seen = []
    assert (
        backend.begin_load(on_load_ready = lambda family: seen.append((family, os.getpid()))) is True
    )
    assert _until(lambda: seen)
    assert seen == [("family-x", os.getpid())]
    assert _until(lambda: not backend._client._callbacks)


def test_a_dead_workers_cleanup_keeps_the_replacements_callbacks(backend):
    backend.status()
    old = backend._client._session
    _respawn(backend)
    woken = []
    backend.add_slot_listener(lambda: woken.append(1))
    # The old reader finishing its cleanup after the replacement took a callback.
    backend._client._mark_dead(old, "exited")
    assert backend.notify_slot() == 1
    assert woken == [1]


def test_a_load_that_never_publishes_drops_its_callback(backend):
    seen = []
    assert backend.begin_load(on_load_ready = seen.append, fail = True) is True
    assert _until(lambda: not backend._client._callbacks)
    assert seen == []


def test_a_slot_listener_runs_in_the_server_until_removed(backend):
    woken = []
    remove = backend.add_slot_listener(lambda: woken.append(1))
    assert backend.notify_slot() == 1
    assert woken == [1]
    assert backend._client._callbacks
    remove()
    assert backend.notify_slot() == 0
    assert woken == [1]
    # The worker's remover closes over the listener, so both go once the server drops the remover.
    del remove
    assert _until(lambda: not backend._client._callbacks)


def test_an_abort_check_answers_from_the_server(backend):
    assert backend.idle_batch_race("p", abort = lambda: True) == {"plan": "p", "aborted": True}
    assert backend.idle_batch_race("p", abort = lambda: False)["aborted"] is False
    assert _until(lambda: not backend._client._callbacks)


def test_slot_turns_keep_their_identity_in_the_server(backend):
    first = backend.reserve_slot_turn()
    second = backend.reserve_slot_turn()
    assert first is not second
    assert backend.slot_turn_ready(first) is True
    assert backend.slot_turn_ready(second) is False
    backend.release_slot_turn(first)
    assert backend.slot_turn_ready(second) is True
    backend.release_slot_turn(second)
    assert backend.slot_turn_count() == 0


def test_generate_sees_the_routes_slot_turn_and_follow_up(backend):
    from core.inference import diffusion

    turn = backend.reserve_slot_turn()
    with diffusion.reserved_slot_turn(turn):
        assert backend.generate(context = True) == {"is_queued_turn": True, "follow_up": False}
    with diffusion.slot_follow_up():
        assert backend.generate(context = True) == {"is_queued_turn": False, "follow_up": True}
    backend.release_slot_turn(turn)


def test_the_generate_lock_is_the_workers_own(backend):
    lock = backend._generate_lock
    assert lock.acquire(blocking = False) is True
    try:
        assert lock.locked() is True
        assert backend.try_render() is False
    finally:
        lock.release()
    assert backend.try_render() is True
    with backend._generate_lock:
        assert backend.try_render() is False
    assert lock.acquire(timeout = 0.1) is True
    lock.release()


def test_a_slot_turn_is_held_in_the_worker(backend):
    with backend.jump_slot_queue():
        assert backend.turn_count() == 1
    assert _until(lambda: backend.turn_count() == 0)


def test_a_rider_is_held_in_the_worker_and_told_of_a_stop(backend):
    stopped = threading.Event()
    with backend.generation_rider(stopped):
        # Entered in frame order, so the Stop sent right behind it already finds it.
        assert backend.stop_riders() == 1
        assert stopped.wait(5)
    assert _until(lambda: backend.stop_riders() == 0)


def test_a_replaced_object_never_reads_as_the_old_one(backend):
    first = backend._thing
    assert backend._thing is first
    for _ in range(20):
        # CPython often reuses the freed id() for the new object.
        backend.renew_thing()
        assert backend._thing is not first
    assert _until(lambda: len(backend._refs) <= 3)


def test_a_replaced_unweakrefable_object_never_reads_as_the_old_one(backend):
    first = backend._slotted
    assert backend._slotted is first
    backend.swap_slotted()
    assert backend._slotted is not first


def test_any_lock_attribute_is_the_workers_own(backend):
    with backend._lock:
        assert backend.try_state() is False
    assert backend.try_state() is True


def test_a_lock_taken_in_a_dead_worker_is_not_released_in_the_new_one(backend):
    lock = backend._lock
    assert lock.acquire(blocking = False) is True
    _respawn(backend)
    lock.release()
    # The new worker's lock was never taken, so it is free and the release above left it alone.
    assert backend.try_state() is True


def test_a_result_from_a_dead_worker_is_never_cached_as_the_new_ones(backend):
    from core.inference.diffusion_worker import _TOKEN

    backend.status()
    old = backend._client.generation
    _respawn(backend)
    ref = backend._wrap("_thing", ("_RemoteRef", "_thing", 1), old)
    assert ref._ref_generation == old
    assert backend._wrap("_thing", ("_RemoteRef", "_thing", 1), old) is not ref
    token = backend._incoming((_TOKEN, 7), old)
    assert token.generation == old
    assert backend._outgoing(token, []) == (_TOKEN, None)


def test_a_lock_held_when_the_worker_died_starts_no_worker_to_release(backend):
    lock = backend._lock
    assert lock.acquire(blocking = False) is True
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    lock.release()
    assert backend._client.pid is None


def test_a_call_pinned_to_a_dead_worker_never_reaches_the_new_one(backend):
    backend.status()
    old = backend._client.generation
    _respawn(backend)
    pid = backend._client.pid
    with pytest.raises(DiffusionWorkerCrashed):
        backend._client.call_from("_lock.release", only_generation = old)
    assert backend._client.pid == pid
    assert backend.try_state() is True


def test_reclaimable_vram_is_read_in_the_worker(backend):
    # This box has no CUDA or XPU device, so the worker's own allocator reports nothing; the call still
    # runs there rather than in the server.
    assert backend.reclaimable_gpu_memory_gb([0]) is None


def test_the_workers_device_cache_is_released_only_while_it_runs(backend, monkeypatch):
    from core.inference import diffusion_worker

    monkeypatch.setattr(diffusion_worker, "_worker_backend", backend)
    backend.status()
    pid = backend._client.pid
    assert diffusion_worker.release_worker_device_cache() is True
    assert backend._client.pid == pid
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    # Dead and not respawned: nothing to release, and no worker started just to release it.
    assert diffusion_worker.release_worker_device_cache() is False
    assert backend._client.pid is None or backend._client._session.dead is not None


def test_idle_account_checks_never_start_a_worker(backend, monkeypatch):
    from core.inference import diffusion_engine_router, diffusion_worker

    monkeypatch.setattr(diffusion_worker, "_worker_backend", backend)
    assert diffusion_engine_router.cancel_generation_for_account("acct-1") is False
    assert backend.loading_repo_ids() == []
    assert backend._client._session is None
    backend.status()
    assert backend.loading_repo_ids() == ["repo-a"]
    with pytest.raises(DiffusionWorkerCrashed):
        backend.crash()
    assert diffusion_engine_router.cancel_generation_for_account("acct-1") is False
    assert backend.loading_repo_ids() == []
    assert backend._client._session.dead is not None


def test_a_load_elsewhere_borrows_the_workers_text_encoders(backend, monkeypatch):
    from core.inference import diffusion, diffusion_te_residency, diffusion_worker

    monkeypatch.setattr(diffusion, "_diffusion_backend", None, raising = False)
    monkeypatch.setattr(diffusion_worker, "_worker_backend", backend)
    # No worker running: nothing to lend, and none is started to find out.
    assert diffusion_te_residency.lend_from_loaded_engine("stt") == 0
    assert backend._client._session is None
    backend.status()
    assert diffusion_te_residency.lend_from_loaded_engine("stt") == 512
    assert diffusion_te_residency.lend_from_loaded_engine("stt", need_mib = 300) == 300


def test_a_remover_whose_worker_is_going_still_returns(backend, monkeypatch):
    remove = backend.add_slot_listener(lambda: None)

    def closed(*_args, **_kwargs):
        raise DiffusionWorkerCrashed("The image worker is unreachable.")

    # The pipe closed before the reader marked the worker dead: still live by generation.
    monkeypatch.setattr(backend._client, "submit", closed)
    assert remove() is None


def test_the_audio_handoff_credits_the_workers_image_model(monkeypatch):
    import core.inference.diffusion_engine_router as router
    import core.inference.gpu_arbiter as arbiter
    from routes import inference as inf

    class WorkerLike:
        _loading = None
        _pending_server = None
        _stopping_servers = 0
        _state = object()

        def __init__(self):
            self._generate_lock = threading.Lock()
            self._lock = threading.Lock()

        def reclaimable_gpu_memory_gb(self, visible):
            assert visible == [0]
            return {0: 9.0}

    snapshot = (arbiter.DIFFUSION, 1)
    monkeypatch.setattr(arbiter, "owner_snapshot", lambda: snapshot)
    monkeypatch.setattr(router, "get_active_diffusion_engine", WorkerLike)
    monkeypatch.setattr(inf, "_visible_gpu_memory_gb", lambda: {0: (4.0, 16.0)})
    availability = inf._native_audio_post_handoff_free_gb(arbiter.DIFFUSION)
    assert availability is not None
    assert availability.reclaimable_gpu_gb == {0: 9.0}
    assert availability.effective_free_gb == {0: 13.0}


def test_get_diffusion_backend_returns_the_worker_proxy(monkeypatch):
    import core.inference.diffusion as diffusion
    import core.inference.diffusion_worker as worker

    monkeypatch.setenv("UNSLOTH_DIFFUSION_WORKER", "1")
    monkeypatch.setattr(worker, "_worker_backend", None)
    proxy = diffusion.get_diffusion_backend()
    try:
        assert type(proxy).__name__ == "DiffusionWorkerBackend"
        assert diffusion.get_diffusion_backend() is proxy
        # The real backend answers from the worker, not this process.
        assert proxy.is_loaded is False
        assert proxy.status()["loaded"] is False
        import inspect

        assert {"sampler", "sd_controls", "shift", "live_preview", "mask_blur"} <= set(
            inspect.signature(proxy.generate).parameters
        )
        assert proxy._client.pid not in (None, os.getpid())
    finally:
        proxy.shutdown()
        monkeypatch.setattr(worker, "_worker_backend", None)


def test_default_stays_in_process(monkeypatch):
    import core.inference.diffusion as diffusion
    monkeypatch.delenv("UNSLOTH_DIFFUSION_WORKER", raising = False)
    assert type(diffusion.get_diffusion_backend()).__name__ == "DiffusionBackend"

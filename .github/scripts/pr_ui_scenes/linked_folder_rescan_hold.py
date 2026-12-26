"""Scene: a message sent in a project whose linked folder keeps rescanning (issue 26520).

The folder (env UNSLOTH_RAG_SOURCE_FOLDERS, kwarg `folder`) holds files over the size limit, so every
timed rescan has files it cannot index. Facts: job time, log growth, API latency, whether a send was held.
"""

from __future__ import annotations

import asyncio
import re
import statistics
import time
import uuid
from pathlib import Path

from pr_ui_scenes._common import Session, api_delete, api_get, api_post
from pr_ui_scenes.chat_stream_content_parity import (
    EXTERNAL_MODEL,
    SHIM,
    _DONE,
    _HEAD,
    _SETTINGS,
    _SP,
    _ScriptedStreamServer,
    _delta,
    _wait_for,
)
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat, send_prompt

HOLD = re.compile(r"Waiting for documents to finish indexing", re.I)
REPLY = "The answer from the model."


def _log_state(home: Path) -> tuple[int, int]:
    size = traces = 0
    for path in (home / "logs" / "server").glob("*.log"):
        raw = path.read_bytes()
        size += len(raw)
        traces += raw.count(b"linked-folder ingestion failed for")
    return size, traces


def _folder(session: Session, pid: str) -> dict:
    return api_get(session, f"/api/rag/linked-folders?scope_type=project&scope_id={pid}")[
        "linkedFolders"
    ][0]


async def drive(
    session: Session,
    out_dir: Path,
    label: str,
    folder: str = "",
    measure_s: float = 60.0,
    first_index_s: float = 1500.0,
    rounds: int = 6,
    slow_reply_s: float = 2.0,
    **_: object,
):
    facts: dict = {}
    shots: list[Path] = []
    shot = out_dir / f"{label}_after_send.png"
    shot.unlink(missing_ok = True)
    listed = api_get(session, "/api/chat/projects")
    for old in listed if isinstance(listed, list) else listed.get("projects", []):
        if old.get("name") == "Course slides":
            api_delete(session, f"/api/chat/projects/{old['id']}")
    pid = str(uuid.uuid4())
    now = int(time.time() * 1000)
    api_post(
        session,
        "/api/chat/projects",
        {"id": pid, "name": "Course slides", "createdAt": now, "updatedAt": now},
    )
    options = api_get(session, "/api/rag/server-source-folders")["folders"]
    job = api_post(
        session,
        f"/api/rag/projects/{pid}/server-linked-folders",
        {"serverFolderId": options[0]["id"]},
    )
    t0 = time.time()
    while time.time() - t0 < first_index_s:
        view = _folder(session, pid)
        if view["lastSyncedAt"]:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"the first index never ended: {view} {job}")
    facts["first_index_s"] = round(time.time() - t0, 1)
    facts["indexed_files"], facts["failure_count"] = view["documentCount"], view["failureCount"]
    facts["folder_error"] = view["error"]
    facts["reason_shown"] = view["failures"][0]["error"] if view["failures"] else None

    size0, traces0 = _log_state(session.home)
    lat, busy, seen, scans = [], 0, set(), 0
    end = time.time() + measure_s
    while time.time() < end:
        t = time.perf_counter()
        view = _folder(session, pid)
        lat.append((time.perf_counter() - t) * 1000)
        busy += bool(view["activeJobId"])
        if view["activeJobId"] and view["activeJobId"] not in seen:
            seen.add(view["activeJobId"])
        time.sleep(0.05)
    size1, traces1 = _log_state(session.home)
    facts["measure_s"] = measure_s
    facts["rescans_seen"] = len(seen)
    facts["share_of_time_rescanning"] = round(busy / len(lat), 2)
    facts["linked_folders_ms_median"] = round(statistics.median(lat), 1)
    facts["linked_folders_ms_max"] = round(max(lat), 1)
    facts["ingestion_failed_lines_logged"] = traces1 - traces0
    facts["log_bytes"] = size1 - size0

    script = [(0.2, _HEAD), (0.1, _delta(REPLY)), (0.1, _delta("", finish = "stop")), (0.05, _DONE)]
    server = _ScriptedStreamServer([script])
    shim = SHIM.replace("__SOURCE__", f"http://127.0.0.1:{server.port}/stream")
    try:
        for existing in api_get(session, "/api/providers/") or []:
            if existing.get("display_name") == "Rescan Scene":
                api_delete(session, f"/api/providers/{existing['id']}")
        provider = api_post(
            session,
            "/api/providers/",
            {
                "provider_type": "custom",
                "display_name": "Rescan Scene",
                "base_url": f"http://127.0.0.1:{server.port}/v1",
                "models": [EXTERNAL_MODEL],
                "available_models": [EXTERNAL_MODEL],
            },
        )["id"]
        extra = dict(_SETTINGS)
        extra["unsloth_chat_last_external_checkpoint"] = f"external::{provider}::{EXTERNAL_MODEL}"
        init = seed_init_script(
            type(
                "A",
                (),
                {"access_token": session.access_token, "refresh_token": session.refresh_token},
            )(),
            [],
            connections_enabled = True,
            extra_local_storage = extra,
        )
        async with open_chat(
            session.base_url,
            init_scripts = [init, shim],
            viewport = (1300, 820),
            headless = True,
            bypass_csp = True,
        ) as sp:
            page = sp.page
            await _wait_for(
                page,
                f"() => (localStorage.getItem('unsloth_chat_external_providers') || '').includes('{provider}')",
                "the external connection never synced",
                60,
            )
            await page.goto(f"{session.base_url}/chat?project={pid}")
            await page.get_by_text("Course slides").first.wait_for(state = "visible", timeout = 30_000)

            # Stands in for the reporter's backend, whose folder requests took 24 to 150 s.
            async def slow(route):
                await asyncio.sleep(slow_reply_s)
                await route.continue_()

            for pattern in ("**/api/rag/linked-folder-jobs/**", "**/api/rag/projects/*/documents"):
                await page.route(pattern, slow)
            facts["folder_replies_delayed_s"] = slow_reply_s
            # Past the first look, which holds on both sides, and into the 30 s repeats: send as soon as
            # the page itself learns of a running rescan.
            await page.wait_for_timeout(8_000)
            waits, held_rounds, caught = [], 0, 0
            for round_ in range(rounds):
                box = page.locator("form:has(textarea) textarea").first
                await box.click()
                await box.fill(f"Question {round_ + 1}: what do the slides say about week 3?")

                async def is_active(response):
                    if "/api/rag/linked-folders?scope_type=project" not in response.url:
                        return False
                    try:
                        body = await response.json()
                    except Exception:  # noqa: BLE001
                        return False
                    return any(f.get("activeJobId") for f in body.get("linkedFolders", []))

                try:
                    async with page.expect_response(is_active, timeout = 65_000):
                        pass
                    caught += 1
                except Exception:  # noqa: BLE001
                    for _ in range(400):
                        if _folder(session, pid)["activeJobId"]:
                            break
                        await page.wait_for_timeout(20)
                await page.wait_for_timeout(100)
                before = await page.get_by_text(REPLY).count()
                t = time.time()
                await box.press("Enter")
                held = False
                while time.time() - t < 90 and await page.get_by_text(REPLY).count() <= before:
                    if not held and await page.get_by_text(HOLD).count():
                        held = True
                        if not held_rounds:
                            await page.wait_for_timeout(700)
                            await page.screenshot(path = str(shot))
                    await page.wait_for_timeout(100)
                waits.append(round(time.time() - t, 1))
                held_rounds += held
                if not shot.exists():
                    await page.wait_for_timeout(500)
                    await page.screenshot(path = str(shot))
                await page.wait_for_timeout(1_500)
            shots.append(shot)
            facts["sends_right_after_page_saw_a_rescan"] = caught
            facts["messages_held"] = f"{held_rounds} of {rounds}"
            facts["seconds_until_answered"] = waits
    finally:
        server.close()
    return shots, facts

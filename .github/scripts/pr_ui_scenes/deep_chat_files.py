import json
import os
import urllib.request
import uuid
from pathlib import Path

from pr_ui_scenes._common import api_get, api_post
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat

FILES = {
    "todo-app/package.json": '{"name": "todos"}',
    "todo-app/README.md": "# Todo app",
    "todo-app/src/app/page.tsx": "export default function Page() { return <main>Todos</main> }",
    "todo-app/src/app/styles.css": "main { padding: 2rem; }",
    "todo-app/src/app/api/todos/route.ts": "export const GET = () => Response.json([])",
    "todo-app/src/app/components/TodoList.tsx": "export const TodoList = () => <ul />",
}


async def drive(session, out_dir, label, **kwargs):
    sid = "todo-" + uuid.uuid4().hex
    folder = session.home / "sandbox" / sid
    folder.mkdir(parents = True)
    (folder / ".unsloth_sandbox").write_text(sid)
    for i, (name, content) in enumerate(FILES.items()):
        path = folder / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(content.encode())
        os.utime(path, (1780100000 + i,) * 2)
    api_post(
        session,
        "/api/chat/threads",
        dict(
            id = sid,
            title = "Todo app",
            modelType = "base",
            modelId = "",
            createdAt = 1780100000000,
            updatedAt = 1780100000000,
        ),
    )
    for i, (role, text) in enumerate(
        [("user", "Create a todo app."), ("assistant", "The project files are ready.")]
    ):
        mid = f"{sid}-{i}"
        payload = dict(
            id = mid,
            threadId = sid,
            parentId = f"{sid}-0" if i else None,
            role = role,
            content = [dict(type = "text", text = text)],
            createdAt = 1780100000001 + i,
        )
        req = urllib.request.Request(
            f"{session.base_url}/api/chat/threads/{sid}/messages/{mid}",
            data = json.dumps(payload).encode(),
            method = "PUT",
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {session.access_token}",
            },
        )
        with urllib.request.urlopen(req, timeout = 30) as response:
            assert json.load(response)["id"] == mid
    data = api_get(session, f"/api/inference/sandbox/{sid}")
    assert Path(data["path"]).resolve() == folder.resolve(), data["path"]
    expected = sorted(list(FILES)[:4] if label == "BEFORE" else FILES)
    names = sorted(f["name"] for f in data["files"])
    assert names == expected, names
    library = sorted(
        item["name"]
        for item in api_get(session, "/api/library")["items"]
        if item["id"].startswith(f"sandbox:{sid}:")
    )
    assert library == sorted(Path(n).name for n in expected), library
    facts = {"listed": names, "library": library, "downloaded": []}
    shot = out_dir / "files.png"
    init = seed_init_script(session, [], extra_local_storage = {"chat_settings_width": "400"})
    async with open_chat(
        session.base_url,
        init_scripts = [init],
        viewport = (1500, 870),
        video_dir = out_dir,
        video_name = "files",
    ) as sp:
        page = sp.page
        try:
            await page.goto(f"{session.base_url}/chat?thread={sid}", wait_until = "domcontentloaded")
            await page.get_by_text("The project files are ready.").first.wait_for(timeout = 45000)
            await page.locator("[data-chat-summary-trigger]").first.wait_for(timeout = 30000)
            await page.keyboard.press("Control+Alt+KeyL")
            panel = page.locator('[data-slot="activity-sidebar"]')
            await panel.locator('button[aria-label*="package.json"]').first.wait_for(timeout = 15000)
            await page.mouse.move(0, 0)
            await page.wait_for_timeout(650)
            text = await panel.inner_text()
            assert all((Path(n).name in text) == (n in expected) for n in FILES), text
            facts["visible"] = [Path(n).name for n in FILES if Path(n).name in text]
            box = await panel.bounding_box()
            await page.screenshot(
                path = str(shot),
                clip = {**box, "height": min(510, box["height"])},
                animations = "disabled",
            )
            for name in expected:
                button = panel.locator(f'button[aria-label*="{Path(name).name}"]').first
                async with page.expect_download(timeout = 10000) as pending:
                    await button.click()
                download = await pending.value
                assert (await download.path()).read_bytes() == FILES[name].encode(), name
                facts["downloaded"].append(name)
        except Exception:
            await page.screenshot(path = str(out_dir / "debug.png"))
            print((await page.locator("body").inner_text())[:1200])
            raise
    return [shot], facts

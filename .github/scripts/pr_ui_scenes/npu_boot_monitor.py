"""Drive Settings with the load computed by each checkout for the same Windows counters."""

import json
import os
import re
import subprocess
from pathlib import Path

from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat

SAMPLE = """
from types import SimpleNamespace
from utils.hardware import hardware as hw
import json
hw.platform = SimpleNamespace(system=lambda: 'Windows')
hw.time = SimpleNamespace(monotonic=lambda: 5.0)
hw._npu_hardware = {'supported': True}
calls = []
def query(cmd):
    assert cmd == hw._NPU_LUID_PS
    calls.append('lookup')
    return '107977'
hw._rocm_windows_counter_stdout_uncached = query
hw._rocm_windows_adapter_engine_samples = lambda luid: [
    ('pid_10_luid_0x00000000_0x0001a5c9_phys_0_eng_0_engtype_Compute', 42.0)
]
print(json.dumps({'load': hw.npu_load_percent(), 'calls': calls}))
"""


async def drive(session, out_dir, label, **kwargs):
    tree = Path(os.environ["WORKSPACE"]) / "temp" / f"uidiff23721_{label.lower()}"
    python = session.home / "unsloth_studio/bin/python"
    sample = subprocess.check_output(
        [python, "-c", SAMPLE],
        cwd = tree / "studio/backend",
        env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(session.home)},
        text = True,
    )
    facts = json.loads(sample.splitlines()[-1])
    assert facts == (
        {"load": None, "calls": []} if label == "BEFORE" else {"load": 42, "calls": ["lookup"]}
    )

    async def hardware(route):
        res = await route.fetch()
        payload = await res.json()
        if "/api/npu/status" in route.request.url:
            payload.update(
                ready = True,
                supported = True,
                runtime_installed = True,
                runtime_running = True,
                hardware = dict(
                    name = "AMD Ryzen AI NPU", present = True, supported = True, family = "XDNA2"
                ),
            )
        else:
            payload["npu_load_percent"] = facts["load"]
        await route.fulfill(response = res, json = payload)

    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1500, 1050),
        video_dir = out_dir,
        video_name = "npu",
    ) as sp:
        page = sp.page
        await page.route("**/api/npu/status*", hardware)
        await page.route(re.compile(r"/api/system(?:\?.*)?$"), hardware)
        await page.reload(wait_until = "domcontentloaded")
        await page.get_by_role("button", name = "Settings", exact = True).click(timeout = 45000)
        await page.get_by_test_id("settings-tab-resources").click()
        card = page.locator('[role=dialog] span[title="AMD Ryzen AI NPU"]').locator("xpath=../..")
        await card.wait_for(timeout = 45000)
        await card.scroll_into_view_if_needed()
        await page.wait_for_timeout(1200)
        facts["tile"] = await card.inner_text()
        assert ("42%" in facts["tile"]) == (label == "AFTER"), facts
        shot = out_dir / "npu.png"
        await card.screenshot(path = shot, animations = "disabled")
        return [shot], facts

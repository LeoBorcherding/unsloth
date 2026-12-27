"""Consume the two real WebView2 panel captures from the Windows staging scene."""

import json
import shutil
from pathlib import Path

from PIL import Image


async def drive(session, out_dir, label, **kwargs):
    side = label.lower()
    src = Path(__file__).resolve().parents[1] / "outputs" / "webview27177" / side
    obs = json.loads((src / "facts.json").read_text(encoding = "utf-8"))
    assert obs["sha"] == (session.home / ".uidiff_sha").read_text().strip()
    assert obs["case"]["tabId"] == obs["final"]["id"] == obs["state"]["id"]
    assert obs["final"]["title"] == "Garden notes" and not obs["final"]["error"]
    error = obs["state"]["error"]
    if side == "before":
        assert "already exists" in error and obs["retries"]
    else:
        assert not error and obs["case"]["background"] == ["ok"]
    facts = {"duplicate": "already exists" in error, "retry_clicks": len(obs["retries"])}
    for key in ("pairs", "navigation"):
        assert len(obs[key]) == 4 and all(len(row) == 2 for row in obs[key])
        errors = [msg for row in obs[key] for msg in row if msg != "ok"]
        assert all("already exists" in msg for msg in errors)
        assert bool(errors) == (side == "before")
        facts[key + "_errors"] = len(errors)
    shot = out_dir / "panel.png"
    shutil.copyfile(src / "panel.png", shot)
    with Image.open(shot) as im:
        assert im.width > 400 and im.height > 250
        im.verify()
    return [shot], facts

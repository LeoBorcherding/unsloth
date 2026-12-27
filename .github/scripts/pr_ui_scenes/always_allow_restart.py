"""Replay a harmless file-read fixture. Only the model stream and acknowledgment are scripted."""

from pr_ui_scenes._common import api_delete, api_get, api_post
from pr_ui_scenes.chat_stream_content_parity import _SETTINGS
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat, send_prompt

STREAM = r"""
(() => {
  const realFetch = window.fetch;
  const enc = new TextEncoder();
  let complete;
  window.fixture = { decisions: [], calls: 0 };
  window.fetch = async (...args) => {
    const url = new URL(args[0]?.url || args[0], location.href);
    if (url.pathname.endsWith('/chat-runs/active') && url.searchParams.has('threadId'))
      return Response.json({}, {status:404});
    if (url.pathname.endsWith('/tool-confirm')) {
      const {decision, approval_id} = JSON.parse(args[1].body);
      fixture.decisions.push([approval_id,decision]);
      setTimeout(complete, 180);
      return Response.json({resolved:true});
    }
    if (!url.pathname.endsWith('/chat/completions')) return realFetch(...args);
    const turn = ++fixture.calls;
    const repeat = sessionStorage.getItem('fixture-repeat') === '1';
    const id = repeat ? 'second-read' : 'first-read';
    return new Response(new ReadableStream({start(c) {
      const frame = data => c.enqueue(enc.encode('data: '+ JSON.stringify(data)+'\n\n'));
      const text = (content,finish_reason=null) => frame({id,object:'chat.completion.chunk',
        choices:[{index:0, delta:{content}, finish_reason}]});
      const done = msg => {
        text(msg); text('', 'stop');
        c.enqueue(enc.encode('data: [DONE]\n\n')); c.close();
      };
      if (!repeat && turn===1) return done('Ready to review the project notes.');
      const call = {tool_call_id:id,tool_name:'read_file',approval_id:id};
      complete = () => {
        frame({...call,type:'tool_approved'});
        frame({...call,type:'tool_end',result:'Release date: Friday.'});
        done(repeat ? 'The release date is still Friday.' : 'The release date is Friday.');
      };
      frame({...call,type:'tool_start',arguments:{path:'notes.txt'},awaiting_confirmation:true});
    }}), {headers:{'Content-Type':'text/event-stream'}});
  };
})();
"""


async def drive(session, out_dir, label, **kwargs):
    model = "Project assistant"
    for p in api_get(session, "/api/providers/") or []:
        if p.get("display_name") == "Approval fixture":
            api_delete(session, f"/api/providers/{p['id']}")
    provider = api_post(
        session,
        "/api/providers/",
        {
            "provider_type": "custom",
            "display_name": "Approval fixture",
            "base_url": "http://127.0.0.1:1/v1",
            "models": [model],
            "available_models": [model],
        },
    )["id"]
    extra = {
        **_SETTINGS,
        "unsloth_chat_last_external_checkpoint": f"external::{provider}::{model}",
        "unsloth_chat_permission_mode": "ask",
        "unsloth_chat_confirm_tool_calls": "true",
    }
    init = seed_init_script(session, [], connections_enabled = True, extra_local_storage = extra)
    async with open_chat(
        session.base_url,
        init_scripts = [init, STREAM],
        viewport = (1250, 920),
        video_dir = out_dir / "video",
        video_name = label,
    ) as sp:
        page = sp.page
        page.set_default_timeout(18000)
        always = page.get_by_role("button", name = "Always allow", exact = True).first

        async def ready():
            await page.wait_for_function(
                "p => (localStorage.getItem('unsloth_chat_external_providers') || '').includes(p)",
                arg = provider,
            )
            await page.locator("form textarea").first.wait_for()

        try:
            await ready()
            await send_prompt(sp, "Let's check the project notes.")
            await page.get_by_text(
                "Ready to review the project notes.", exact = True
            ).first.wait_for()
            await page.wait_for_timeout(1000)
            await send_prompt(sp, "Read notes.txt and check the release date.")
            await always.click()
            await page.get_by_text("The release date is Friday.", exact = True).first.wait_for()
            assert await page.evaluate("fixture.decisions") == [["first-read", "allow"]]
            await page.wait_for_timeout(1100)
            await page.evaluate("sessionStorage.setItem('fixture-repeat', '1')")
            await page.reload(wait_until = "domcontentloaded")
            await ready()
            prior = page.get_by_text("The release date is Friday.", exact = True).first
            if not await prior.is_visible():
                await page.get_by_text("Let's check the project notes", exact = False).first.click()
            await prior.wait_for()
            await send_prompt(sp, "Check notes.txt again.")
            if label.upper() == "BEFORE":
                await always.wait_for()
            else:
                await page.get_by_text(
                    "The release date is still Friday.", exact = True
                ).first.wait_for()
            await page.wait_for_timeout(750)
            facts = await page.evaluate("fixture")
            facts["prompt_visible"] = await always.is_visible()
            assert facts["calls"] == 1
            assert facts["prompt_visible"] == (label.upper() == "BEFORE"), facts
            assert facts["decisions"] == (
                [] if facts["prompt_visible"] else [["second-read", "allow"]]
            ), facts
            path = out_dir / f"{label}_reopened.png"
            box = await page.locator('[data-role="assistant"]').last.bounding_box()
            left = max(0, min(430, int(box["x"]) - 20))
            top = max(0, min(460, int(box["y"]) - 225))
            await page.screenshot(
                path = str(path), clip = {"x": left, "y": top, "width": 820, "height": 355}
            )
            return [path], facts
        except Exception:
            await page.screenshot(path = str(out_dir / "debug.png"))
            print("fixture:", await page.evaluate("fixture"), flush = True)
            raise

from pathlib import Path
from pr_ui_scenes._common import api_get, api_post, api_delete
from pr_ui_scenes.chat_stream_content_parity import _SETTINGS, _SP, _wait_for, _ScriptedStreamServer
from studio_test_kit.ui import open_chat, send_prompt
from studio_test_kit.auth import seed_init_script

MODEL = "browser-test"
URL = "https://www.google.com/search?q=example"
SHIM = r"""
(() => {
  const target = "https://www.google.com/search?q=example";
  const original = window.fetch.bind(window);
  const html = `<!doctype html><html><head><title>Google Search</title></head><body style="font:16px Arial; margin:24px">
    <div>If you're having trouble accessing Google Search, please&nbsp;<a href="/search?q=example">click here</a>, or send&nbsp;<a href="https://support.google.com/websearch">feedback</a>.</div></body></html>`;
  let finish;
  const result = new Promise(done => finish = done);
  window.fetch = async (...args) => {
    const url = typeof args[0] === "string" ? args[0] : args[0].url;
    if (url.includes("/api/browser/fetch") && JSON.parse(args[1].body).url === target) {
      window.__fixture = true;
      return Response.json({url:target,base:target,html,refresh:null},{headers:{"X-Unsloth-Browser-Kind":"html"}});
    }
    if (url.includes("/api/inference/browser-action-result")) {
      window.__result = JSON.parse(args[1].body).result;
      finish(window.__result);
      return Response.json({ok:true});
    }
    if (!/chat\/completions|generate\/stream/.test(url)) return original(...args);
    const stream = new ReadableStream({async start(controller) {
      const send = event => controller.enqueue(new TextEncoder().encode("data: "+(typeof event==="string"?event:JSON.stringify(event))+"\n\n"));
      const delta = (delta,finish_reason=null) => send({id:"fixture",object:"chat.completion.chunk",model:"browser-test",choices:[{index:0,delta,finish_reason}]});
      const tool = {tool_name:"browser_navigate",tool_call_id:"browser_1"};
      delta({role:"assistant",content:""});
      send({type:"tool_start",...tool,arguments:{url:target}});
      send({type:"tool_output",...tool,browser_action:{id:"fixture_nav",session_id:"test",op:"navigate",url:target}});
      const answer = await result;
      const output = answer.ok ? answer.text : answer.error;
      send({type:"tool_end",...tool,result:output});
      delta({content:"**Browser tool result**\n\n"+output.replaceAll("\n","  \n")});
      delta({},"stop");
      send("[DONE]");
      controller.close();
    }});
    return new Response(stream,{headers:{"Content-Type":"text/event-stream"}});
  };
})();
"""


async def drive(session, out_dir: Path, label: str, **kwargs):
    server = _ScriptedStreamServer([])
    try:
        for prov in api_get(session, "/api/providers/") or []:
            if prov.get("display_name") == "Browser fixture":
                api_delete(session, "/api/providers/" + prov["id"])
        pid = api_post(
            session,
            "/api/providers/",
            dict(
                provider_type = "custom",
                display_name = "Browser fixture",
                base_url = f"http://127.0.0.1:{server.port}/v1",
                models = [MODEL],
                available_models = [MODEL],
            ),
        )["id"]
        extra = {
            **_SETTINGS,
            "unsloth_chat_last_external_checkpoint": f"external::{pid}::{MODEL}",
            "unsloth_browser_agent": {"state": {"enabled": True}, "version": 2},
        }
        init = seed_init_script(session, [], connections_enabled = True, extra_local_storage = extra)
        async with open_chat(
            session.base_url, init_scripts = [init, SHIM], viewport = (1440, 860), headless = True
        ) as sp:
            page = sp.page
            await _wait_for(
                page,
                f"""() => localStorage.getItem('unsloth_chat_external_providers')?.includes('{pid}')""",
                "provider missing",
                45,
            )
            await page.wait_for_timeout(1800)
            try:
                await send_prompt(_SP(page), f"Open {URL} and show the browser tool result.")
                await page.wait_for_function(
                    "() => !!window.__result && document.body.innerText.includes('Browser tool result')",
                    timeout = 30000,
                )
                await page.wait_for_timeout(1200)
                result = await page.evaluate("window.__result")
                assert await page.evaluate("window.__fixture")
                print(label, result)
                if label == "BEFORE":
                    assert result["ok"] and "trouble accessing Google Search" in result["text"]
                else:
                    assert not result["ok"] and "attach" in result["error"]
                shot = out_dir / f"{label}_browser.png"
                await page.screenshot(
                    path = str(shot), clip = {"x": 280, "y": 0, "width": 1160, "height": 490}
                )
                return [shot], {
                    "ok": result["ok"],
                    "result": result.get("text") or result.get("error"),
                }
            except Exception:
                await page.screenshot(path = str(out_dir / f"{label}_diagnostic.png"))
                print(
                    "status",
                    await page.evaluate("({fixture:!!window.__fixture,result:window.__result})"),
                )
                raise
    finally:
        server.close()

// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[path = "support/process.rs"]
mod process;

#[path = "support/provider.rs"]
mod provider;

#[path = "tui_cli/sessions.rs"]
mod sessions;

use process::{CTRL_C, ENTER, ProcessSandbox, PtyAction, PtyProcess};
use provider::{ProviderRequest, ProviderServer};

#[test]
fn tui_renders_a_fresh_session_at_representative_sizes_and_settles_on_quit() {
    let sandbox = ProcessSandbox::offline("http://127.0.0.1:1/v1");
    sandbox.install_invalid_plugin("com.example.first");
    sandbox.install_invalid_plugin("com.example.second");

    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    tui.execute(&[
        PtyAction::WaitFor("offline"),
        // Plugin diagnostics stay out of the transcript, each counted once.
        PtyAction::WaitFor("⚠ 2 warnings · F2"),
        PtyAction::Key(b"\x1bOQ"),
        // F2 shows them one at a time in place of the composer; → pages.
        PtyAction::WaitFor("com.example.first"),
        PtyAction::AssertScreen("Warnings · 1 of 2"),
        PtyAction::Key(b"\x1b[C"),
        PtyAction::WaitFor("com.example.second"),
        PtyAction::Key(b"\x1b"),
        PtyAction::Resize { rows: 24, cols: 80 },
        PtyAction::WaitFor("offline"),
        PtyAction::Resize { rows: 12, cols: 40 },
        PtyAction::WaitFor("offline"),
        PtyAction::Resize {
            rows: 40,
            cols: 140,
        },
        PtyAction::WaitFor("offline"),
    ]);
    let screen = tui.screen();
    assert!(
        screen.contains("offline"),
        "configured model missing:\n{screen}"
    );

    tui.send(CTRL_C);
    // A second Ctrl-C confirms quit if the first one only dismisses transient UI.
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(
        !output.contains("did not settle"),
        "TUI cleanup failed: {output}"
    );
    assert!(
        !output.contains("cleanup timed out"),
        "TUI cleanup timed out: {output}"
    );
}

/// The next main-agent turn; anything else the session sends gets a plain answer.
fn main_turn(provider: &ProviderServer) -> ProviderRequest {
    loop {
        let request = provider.request();
        if request.body["messages"][0]["content"]
            .as_str()
            .is_some_and(|text| text.contains("### PRIMARY OBJECTIVE"))
        {
            return request;
        }
        request.text("ok");
    }
}

#[test]
fn ctrl_c_quits_after_an_answered_question() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 30, 100);
    tui.wait_for_screen("offline");
    tui.type_text("ask me");
    tui.send(ENTER);
    main_turn(&provider).tool(
        "ask-1",
        "ask_user",
        &serde_json::json!({"questions": [{
            "id": "pick", "prompt": "Pick one option",
            "options": [
                {"label": "Alpha", "description": "first"},
                {"label": "Beta", "description": "second"}
            ]
        }]}),
    );
    tui.wait_for_screen("Pick one option");
    tui.type_text("1");
    tui.send(ENTER);
    main_turn(&provider).text("ANSWER_RECEIVED");
    tui.wait_until(
        |screen| screen.contains("ANSWER_RECEIVED") && screen.contains("Ask anything"),
        "idle composer after the answered turn",
    );

    tui.send(CTRL_C);
    tui.wait_for_screen("again to quit");
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("did not settle"), "{output}");
}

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

#[test]
fn approve_changes_asks_before_write_file_and_deny_leaves_the_file_unchanged() {
    let provider = provider::ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let settings_path = sandbox.agent_dir().join("settings.json");
    let mut settings: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&settings_path).unwrap()).unwrap();
    settings["runtime"] = serde_json::json!({"approveChanges": true});
    std::fs::write(&settings_path, settings.to_string()).unwrap();
    let target = sandbox.project().join("notes.txt");
    let original = "ORIGINAL_NOTES\n";
    std::fs::write(&target, original).unwrap();
    let file_changed = || std::fs::read_to_string(&target).unwrap() != original;

    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 30, 120);
    tui.wait_for_screen("offline");
    tui.type_text("Rewrite notes.txt");
    tui.send(ENTER);
    provider.request().tool(
        "call_write_1",
        "write_file",
        &serde_json::json!({"path": "notes.txt", "content": "CHANGED_BY_MODEL\n"}),
    );
    // Stop at whichever comes first: the approval prompt, or the write landing.
    let screen = tui.wait_until(
        |screen| (screen.contains("Allow") && screen.contains("Deny")) || file_changed(),
        "approval prompt for write_file (or the file being written)",
    );
    assert!(
        !file_changed(),
        "write_file ran without approval; notes.txt now {:?}; screen:\n{screen}",
        std::fs::read_to_string(&target).unwrap()
    );
    assert!(
        screen.contains("write_file"),
        "approval prompt does not name write_file:\n{screen}"
    );

    // Option 2 is Deny.
    tui.type_text("2");
    tui.send(ENTER);
    let follow_up = provider.request();
    let history = follow_up.body["messages"].to_string();
    assert!(
        history.contains("denied") || history.contains("Denied"),
        "tool result sent back to the model does not report the denial: {history}"
    );
    follow_up.text("DENIAL_ACKNOWLEDGED");
    tui.wait_for_screen("DENIAL_ACKNOWLEDGED");
    assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    // Ctrl-C doesn't arm quit after an answered approval, so Drop kills the TUI.
    drop(tui);
}

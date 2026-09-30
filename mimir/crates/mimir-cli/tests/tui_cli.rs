#[path = "support/process.rs"]
mod process;

#[path = "tui_cli/plan.rs"]
mod plan;

#[path = "support/provider.rs"]
mod provider;

#[path = "tui_cli/sessions.rs"]
mod sessions;

#[cfg(unix)]
#[path = "tui_cli/shell.rs"]
mod shell;

use process::{CTRL_C, ProcessSandbox, PtyAction, PtyProcess};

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
        PtyAction::WaitFor("Warnings · 1 of 2"),
        PtyAction::AssertScreen("com.example.first"),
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
fn keymaps_card_is_compact_inline_help_in_the_real_tui() {
    let sandbox = ProcessSandbox::offline("http://127.0.0.1:1/v1");
    let mut tui = PtyProcess::spawn(&sandbox, &[], 42, 100);
    tui.wait_for_screen("? keymaps");
    tui.send(b"?");
    tui.wait_for_screen("Expand response");
    let frame = tui.screen_snapshot();
    assert!(frame.contents().contains("mimir agent"));
    assert!(frame.contents().contains("Ask anything"));
    let accent = keymap_cell(&frame, "Shift+Tab").fgcolor();
    assert_ne!(keymap_cell(&frame, "Keymaps").fgcolor(), accent);
    assert!(keymap_cell(&frame, "Keymaps").bold());
    assert!(frame.contents().contains("⌨\u{fe0e} Keymaps"));
    assert_eq!(
        keymap_cell(&frame, "Keymaps").bgcolor(),
        keymap_cell(&frame, "mimir agent").bgcolor()
    );
    assert_ne!(
        keymap_cell(&frame, "Chat and Plan").fgcolor(),
        keymap_cell(&frame, "Keymaps").fgcolor()
    );
    assert!(!keymap_cell(&frame, "Chat and Plan").bold());
    for (cols, rule_width) in [(100, 62), (36, 32)] {
        tui.resize(24, cols);
        let text = tui.wait_until(
            |text| {
                text.contains("Expand response")
                    && text.contains(&format!("╰{}╯", "─".repeat(rule_width)))
                    && !text.contains('▌')
            },
            "inline card reflow",
        );
        println!("=== inline keymaps at {cols} columns ===\n{text}");
    }
    tui.type_text("draft?");
    tui.wait_for_screen("draft?");
    tui.send(b"\x15");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"));
}

fn keymap_cell<'a>(screen: &'a vt100::Screen, token: &str) -> &'a vt100::Cell {
    let (rows, cols) = screen.size();
    for row in 0..rows {
        let text = (0..cols)
            .map(|col| screen.cell(row, col).unwrap().contents())
            .collect::<String>();
        if let Some(byte) = text.find(token) {
            let col =
                u16::try_from(text[..byte].chars().filter(|ch| *ch != '\u{fe0e}').count()).unwrap();
            return screen.cell(row, col).unwrap();
        }
    }
    panic!("missing {token:?}:\n{}", screen.contents());
}

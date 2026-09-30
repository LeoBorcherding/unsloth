use std::{cell::Cell, fs, time::Duration};

use serde_json::{Value, json};
use vt100::{Color, Screen};

use super::{
    process::{
        CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants,
        canonical_session_files,
    },
    provider::ProviderServer,
};

const ROWS: u16 = 40;
const COLS: u16 = 100;
const CTRL_T: &[u8] = b"\x14";
thread_local! {
    /// Shell output keeps one non-default foreground in every frame, whatever
    /// the theme; the first output cell seen by this test fixes it.
    static SHELL_FOREGROUND: Cell<Option<Color>> = const { Cell::new(None) };
}

fn shell_foreground(cell: &vt100::Cell) -> Color {
    SHELL_FOREGROUND.with(|color| {
        let expected = color.get().unwrap_or_else(|| cell.fgcolor());
        color.set(Some(expected));
        expected
    })
}

#[test]
fn shell_live_frames_keep_output_style_through_completion_expand_and_resize() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    sandbox.install_invalid_plugin("com.example.live-overlay");
    fs::write(
        sandbox.project().join("frames.sh"),
        "printf '\\033[0m\\033[1;97mFIRST_FRAME\\033[0m\\033['\n\
         while [ ! -f second ]; do sleep 0.01; done\n\
         printf '31m\\nSECOND_FRAME\\033[0m\\n'\n\
         while [ ! -f final ]; do sleep 0.01; done\n\
         printf '### Result\\nFINAL_FRAME\\n'\n",
    )
    .unwrap();
    let mut tui = start(&sandbox);
    let _gates = ReleaseGatesOnDrop(&sandbox, &["second", "final"]);
    prompt(&mut tui, &provider, "Exercise phased shell output.");
    provider.request_showing(|| tui.screen()).tool(
        "phases",
        "shell",
        &json!({
            "command": "sh frames.sh \\\n  --first-command-continuation \\\n  --second-command-continuation",
            "yield_time_ms": 30_000, "timeout_seconds": 60
        }),
    );

    tui.wait_for_screen("FIRST_FRAME");
    let first = tui.screen_snapshot();
    assert_output_style(&first, "FIRST_FRAME");
    assert_first_paint(&tui, "FIRST_FRAME");
    assert!(!first.contents().contains("(no output)"));
    assert!(!first.contents().contains("[1;97m"));

    // The warning overlay leaves live output visible and keeps the original
    // geometry for byte-by-byte first-paint assertions below.
    tui.send(b"\x1bOQ");
    tui.wait_for_screen("com.example.live-overlay");
    fs::write(sandbox.project().join("second"), "release").unwrap();
    tui.wait_for_screen("SECOND_FRAME");
    assert!(
        tui.screen().contains("com.example.live-overlay"),
        "overlay must stay open during live output"
    );
    tui.send(b"\x1b");
    tui.wait_until(
        |screen| !screen.contains("com.example.live-overlay") && screen.contains("SECOND_FRAME"),
        "updated transcript after closing the overlay",
    );
    let intermediate = tui.screen_snapshot();
    for token in ["FIRST_FRAME", "SECOND_FRAME"] {
        assert_output_style(&intermediate, token);
        assert_eq!(intermediate.contents().matches(token).count(), 1);
    }
    assert_first_paint(&tui, "SECOND_FRAME");
    assert!(!intermediate.contents().contains("31m"));
    assert!(!intermediate.contents().contains("Ran sh"));

    fs::write(sandbox.project().join("final"), "release").unwrap();
    let completed = provider.request_showing(|| tui.screen());
    let canonical = last_tool_content(&completed.body);
    assert!(
        canonical.contains("Process completed, exit code 0"),
        "{canonical}"
    );
    assert_eq!(canonical.matches("FIRST_FRAME").count(), 1, "{canonical}");
    // Native tools already normalize controls in model-facing drained output.
    // UI envelope projection must leave that canonical result intact.
    assert!(
        canonical.starts_with(
            "Process completed, exit code 0\nFIRST_FRAME\nSECOND_FRAME\n### Result\nFINAL_FRAME\n"
        ),
        "canonical output was changed by presentation: {canonical:?}"
    );
    completed.text("Shell frame exercise finished.");
    tui.wait_for_screen("Shell frame exercise finished.");
    let preview = tui.screen_snapshot();
    for token in ["FIRST_FRAME", "SECOND_FRAME", "### Result", "FINAL_FRAME"] {
        assert_output_style(&preview, token);
        assert_eq!(
            preview.contents().matches(token).count(),
            1,
            "{}",
            preview.contents()
        );
    }
    assert_first_paint(&tui, "FINAL_FRAME");
    assert_success_preview(&preview, "sh frames.sh");
    assert_connected_command(&first, "--first-command-continuation");
    assert_connected_command(&first, "--second-command-continuation");
    assert_connected_command(&preview, "--first-command-continuation");
    assert!(
        row_containing(&first, "FIRST_FRAME")
            .trim_start()
            .starts_with("└ ")
    );
    assert!(
        first.contents().contains("Running sh frames.sh"),
        "{}",
        first.contents()
    );
    assert_ne!(
        text_cells(&first, "sh frames.sh")[0].fgcolor(),
        SHELL_FOREGROUND.with(Cell::get).unwrap()
    );

    assert_expansion_roundtrip_after_resize(&mut tui);
    quit(tui);
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn shell_success_omits_routine_completion_footer_but_failure_stays_visible() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    fs::write(
        sandbox.project().join("failure.sh"),
        "printf 'FAILURE_OUTPUT\\n'; exit 7\n",
    )
    .unwrap();
    let mut tui = start(&sandbox);
    prompt(
        &mut tui,
        &provider,
        "Run a quiet success, then a failing command.",
    );
    provider
        .request_showing(|| tui.screen())
        .tool("quiet", "shell", &json!({"command":"true"}));
    provider.request_showing(|| tui.screen()).tool(
        "failure",
        "shell",
        &json!({"command":"sh failure.sh"}),
    );
    provider
        .request_showing(|| tui.screen())
        .text("Both shell outcomes checked.");
    tui.wait_for_screen("Both shell outcomes checked.");
    let frame = tui.screen_snapshot();
    assert!(
        frame.contents().contains("(no output)"),
        "{}",
        frame.contents()
    );
    assert!(frame.contents().contains("exit 7"), "{}", frame.contents());
    assert_output_style(&frame, "FAILURE_OUTPUT");
    assert_success_preview(&frame, "true");
    quit(tui);
}

#[test]
fn shell_pending_inspection_is_id_free_and_resolves_to_original_command() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    fs::write(
        sandbox.project().join("retained.sh"),
        "while [ ! -f inspect ]; do sleep 0.01; done\n\
         printf '\\033[1;97mINSPECT_FRAME\\033[0m\\n'\n\
         while [ ! -f finish ]; do sleep 0.01; done\n\
         printf 'INSPECT_FINAL\\n'\n",
    )
    .unwrap();
    let mut tui = start(&sandbox);
    let _gates = ReleaseGatesOnDrop(&sandbox, &["inspect", "finish"]);
    prompt(&mut tui, &provider, "Start the retained fixture.");
    provider.request_showing(|| tui.screen()).tool(
        "launch",
        "shell",
        &json!({"command":"sh retained.sh", "yield_time_ms":250, "timeout_seconds":60}),
    );
    let launched = provider.request_showing(|| tui.screen());
    let content = last_tool_content(&launched.body);
    let session = content
        .strip_prefix("Process running with session ID ")
        .and_then(|rest| rest.lines().next())
        .expect("yielded process must return its model-visible handle")
        .parse::<u32>()
        .unwrap();
    launched.text("The background fixture is running.");
    tui.wait_for_screen("The background fixture is running.");
    // A finished launch is frozen; the process runs on in the background.
    assert!(tui.screen().contains("Ran sh retained.sh"));
    prompt(&mut tui, &provider, "Inspect that background fixture.");
    provider.request_showing(|| tui.screen()).tool(
        "inspect",
        "shell",
        &json!({"action":"inspect", "session_id":session, "yield_time_ms":30_000}),
    );
    tui.wait_until_for(
        Duration::from_secs(10),
        |screen| screen.contains("Waiting for background terminal"),
        "pending inspection before command metadata",
    );
    let pending = tui.screen_snapshot();
    assert_no_numeric_heading(&pending.contents());
    // The status line names the pending poll; it adds no transcript row.
    assert_eq!(pending.contents().matches("Ran sh retained.sh").count(), 1);

    fs::write(sandbox.project().join("inspect"), "release").unwrap();
    fs::write(sandbox.project().join("finish"), "release").unwrap();
    let inspected = provider.request_showing(|| tui.screen());
    let canonical = last_tool_content(&inspected.body);
    assert!(
        canonical.starts_with(&format!(
            "Process completed with session ID {session}, exit code 0\n"
        )),
        "{canonical}"
    );
    inspected.text("Inspection exercise finished.");
    tui.wait_for_screen("Inspection exercise finished.");
    let completed = tui.screen_snapshot();
    assert_success_preview(&completed, "sh retained.sh");
    assert_output_style(&completed, "INSPECT_FRAME");
    assert_output_style(&completed, "INSPECT_FINAL");
    assert_first_paint(&tui, "INSPECT_FRAME");
    assert_first_paint(&tui, "INSPECT_FINAL");
    assert_eq!(completed.contents().matches("INSPECT_FRAME").count(), 1);
    assert!(
        !completed
            .contents()
            .contains("Waiting for background terminal")
    );
    quit(tui);
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn manual_shell_public_output_survives_session_reopen_without_model_guidance() {
    let sandbox = ProcessSandbox::offline("http://127.0.0.1:1/v1");
    fs::write(
        sandbox.project().join("public.sh"),
        "printf 'Retained terminal status: literal output\\n'\n",
    )
    .unwrap();
    let mut tui = start(&sandbox);
    tui.type_text("!sh public.sh");
    tui.send(ENTER);
    tui.wait_for_screen("Retained terminal status: literal output");
    quit(tui);
    let persisted = fs::read_to_string(&canonical_session_files(&sandbox)[0]).unwrap();
    assert!(persisted.contains("model_guidance") && persisted.contains("<terminal_status>"));

    let mut reopened = start(&sandbox);
    reopened.type_text("/sessions");
    reopened.send(ENTER);
    reopened.wait_for_screen("Sessions");
    reopened.send(ENTER);
    reopened.wait_for_screen("Retained terminal status: literal output");
    let frame = reopened.screen();
    assert_eq!(
        frame.matches("Retained terminal status:").count(),
        1,
        "{frame}"
    );
    assert!(
        !frame.contains("- session_id:") && !frame.contains("<terminal_status>"),
        "{frame}"
    );
    quit(reopened);
    assert_durable_session_invariants(&sandbox);
}

// An assertion must not strand a shell waiting on a test-owned file barrier.
struct ReleaseGatesOnDrop<'a>(&'a ProcessSandbox, &'static [&'static str]);

impl Drop for ReleaseGatesOnDrop<'_> {
    fn drop(&mut self) {
        for gate in self.1 {
            let _ = fs::write(self.0.project().join(gate), "release");
        }
    }
}

fn assert_expansion_roundtrip_after_resize(tui: &mut PtyProcess) {
    tui.send(CTRL_T);
    tui.wait_for_screen("✓");
    assert_output_style(&tui.screen_snapshot(), "FIRST_FRAME");
    assert_no_numeric_heading(&tui.screen());
    tui.wait_for_screen("Ctrl+N to show more");
    let footer_col = row_containing(&tui.screen_snapshot(), "Ctrl+N to show more")
        .find("Ctrl+N")
        .unwrap();
    tui.resize(ROWS, 80);
    tui.wait_until(
        |screen| {
            screen.contains("FINAL_FRAME")
                && screen
                    .lines()
                    .any(|line| line.find("Ctrl+N to show more") == Some(footer_col - 10))
        },
        "expanded transcript repainted at 80 columns",
    );
    assert_output_style(&tui.screen_snapshot(), "FINAL_FRAME");
    tui.send(b"\x1b"); // Esc closes the transcript expansion.
    tui.wait_until(
        |screen| {
            screen.contains("Ran sh frames.sh")
                && screen.contains("Ask anything")
                && !screen.contains('✓')
        },
        "compact shell preview after resize",
    );
    assert_success_preview(&tui.screen_snapshot(), "sh frames.sh");
}

fn start(sandbox: &ProcessSandbox) -> PtyProcess {
    let tui = PtyProcess::spawn(sandbox, &["--approve"], ROWS, COLS);
    tui.wait_for_screen("offline");
    tui
}

fn prompt(tui: &mut PtyProcess, provider: &ProviderServer, text: &str) {
    tui.type_text(text);
    tui.send(ENTER);
    let routing = provider.request_showing(|| tui.screen());
    assert!(
        routing.body["messages"]
            .to_string()
            .contains("Mimir's mode router")
    );
    routing.text("MODE: [CODE]");
}

fn quit(mut tui: PtyProcess) {
    // Text can paint before the turn's terminal event; do not turn quit into
    // cancellation by sending Ctrl-C while the streaming footer is still shown.
    tui.wait_for_screen("Enter: send | Shift+Tab: mode");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("did not settle"), "{output}");
    assert!(!output.contains("cleanup timed out"), "{output}");
}

fn last_tool_content(body: &Value) -> &str {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|message| message["role"] == "tool")
        .and_then(|message| message["content"].as_str())
        .expect("canonical model-visible tool result")
}

fn assert_success_preview(frame: &Screen, command: &str) {
    let text = frame.contents();
    assert!(text.contains(&format!("Ran {command}")), "{text}");
    assert!(!text.contains("completed ·"), "{text}");
    assert!(!text.contains("exit 0"), "{text}");
    assert!(!text.contains("Process completed"), "{text}");
    assert_no_numeric_heading(&text);
}

fn assert_no_numeric_heading(text: &str) {
    for obsolete in [
        "Command ",
        "Inspect command",
        "Inspecting command",
        "· session ",
    ] {
        assert!(
            !text.contains(obsolete),
            "obsolete native heading {obsolete:?}:\n{text}"
        );
    }
}

fn row_containing(frame: &Screen, text: &str) -> String {
    frame
        .rows(0, frame.size().1)
        .find(|row| row.contains(text))
        .unwrap_or_else(|| panic!("missing {text:?}:\n{}", frame.contents()))
}

fn text_cells<'a>(frame: &'a Screen, text: &str) -> Vec<&'a vt100::Cell> {
    let (row, line) = frame
        .rows(0, frame.size().1)
        .enumerate()
        .find(|(_, row)| row.contains(text))
        .unwrap_or_else(|| panic!("missing {text:?}:\n{}", frame.contents()));
    // Test tokens are ASCII; their prefixes use single-cell glyphs plus VS15.
    let col = line[..line.find(text).unwrap()]
        .chars()
        .filter(|c| *c != '\u{fe0e}')
        .count();
    (col..col + text.len())
        .map(|col| {
            frame
                .cell(u16::try_from(row).unwrap(), u16::try_from(col).unwrap())
                .unwrap()
        })
        .collect()
}

fn assert_output_style(frame: &Screen, text: &str) {
    for (offset, cell) in text_cells(frame, text).iter().enumerate() {
        let expected = shell_foreground(cell);
        assert_ne!(expected, Color::Default, "shell output has no theme color");
        assert_eq!(
            cell.fgcolor(),
            expected,
            "wrong shell foreground at {text:?} + {offset}:\n{}",
            frame.contents()
        );
        assert!(
            !cell.bold(),
            "shell output inherited bold at {text:?} + {offset}"
        );
        // vt100 0.16.2 represents DIM. Nord uses its dedicated muted foreground,
        // not DIM; assert that ANSI output did not change either intensity bit.
        assert!(
            !cell.dim(),
            "shell output inherited DIM at {text:?} + {offset}"
        );
        assert!(
            !cell.inverse(),
            "shell output inherited inverse at {text:?} + {offset}"
        );
    }
}

fn assert_first_paint(tui: &PtyProcess, token: &str) {
    // Replay byte-by-byte only before any resize. This observes the first cells
    // painted with the token, even if one PTY read batches a later correcting draw.
    let mut parser = vt100::Parser::new(ROWS, COLS, 0);
    for byte in tui.raw_bytes() {
        parser.process(&[byte]);
        if Some(&byte) == token.as_bytes().last() && parser.screen().contents().contains(token) {
            assert_output_style(parser.screen(), token);
            return;
        }
    }
    panic!("token was never painted: {token:?}");
}

fn assert_connected_command(frame: &Screen, token: &str) {
    let row = row_containing(frame, token);
    assert!(
        row.trim_start().starts_with("│ "),
        "disconnected shell continuation: {row:?}"
    );
}

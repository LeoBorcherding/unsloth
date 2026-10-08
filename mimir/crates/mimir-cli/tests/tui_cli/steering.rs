use super::{
    process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants},
    provider::ProviderServer,
};

const ESC: &[u8] = b"\x1b";
const STEERING: &str = "Steer toward the pending preview.";
const PENDING_ROW: &str = "↳ queued · Steer toward the pending preview.";

#[test]
fn goal_steering_waits_beside_the_composer_and_commits_once() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 16, 100);
    tui.wait_for_screen("offline");
    tui.type_text("/goal 30m Finish the steering check.");
    tui.send(ENTER);
    let first = provider.request_showing(|| tui.screen());
    let busy = tui.wait_until(|screen| screen.contains("Esc: interrupt"), "busy goal run");

    tui.type_text(STEERING);
    tui.send(ENTER);
    let pending = tui.wait_until(
        |screen| screen.contains(PENDING_ROW),
        "pending steering beside the composer",
    );
    assert_eq!(pending.matches(STEERING).count(), 1, "{pending}");
    let pending_row = row_of(&pending, PENDING_ROW);
    let status_row = row_of(&pending, "Goal · Working");
    assert_eq!(pending_row + 1, status_row, "{pending}");
    assert_eq!(
        rows(&busy)[1..=pending_row],
        rows(&pending)[1..pending_row]
            .iter()
            .copied()
            .chain([""])
            .collect::<Vec<_>>(),
        "busy:\n{busy}\npending:\n{pending}"
    );

    first.text("First answer.");
    let second = provider.request_showing(|| tui.screen());
    let delivered = tui.wait_until(
        |screen| screen.contains(&format!("> {STEERING}")) && !screen.contains("↳ queued"),
        "steering delivered into the transcript",
    );
    assert_eq!(delivered.matches(STEERING).count(), 1, "{delivered}");
    let context = second.body["messages"].to_string();
    assert_eq!(context.matches(STEERING).count(), 1, "{context}");

    tui.send(ESC);
    second.text("Second answer.");
    let settled = tui.wait_until(
        |screen| !screen.contains("Esc: interrupt"),
        "interrupted goal run settles",
    );
    assert_eq!(settled.matches(STEERING).count(), 1, "{settled}");
    assert!(!settled.contains("↳ queued"), "{settled}");

    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn ordinary_steering_does_not_interrupt_a_running_tool() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    std::fs::write(sandbox.project().join("steering.sh"),
        "printf 'TOOL_STARTED\\n'\nwhile [ ! -f release ]; do sleep 0.01; done\nprintf 'TOOL_SURVIVED\\n'\n").unwrap();
    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    tui.wait_for_screen("offline");
    tui.type_text("Run the gated tool.");
    tui.send(ENTER);
    provider.request_showing(|| tui.screen()).tool(
        "survivor",
        "shell",
        &serde_json::json!({
            "command": "sh steering.sh", "yield_time_ms": 30_000, "timeout_seconds": 60
        }),
    );
    tui.wait_for_screen("TOOL_STARTED");
    tui.type_text(STEERING);
    tui.send(ENTER);
    let pending = tui.wait_until(
        |screen| screen.contains(PENDING_ROW),
        "pending ordinary steering",
    );
    println!("=== ordinary pending ===\n{pending}");
    provider.assert_no_request();
    std::fs::write(sandbox.project().join("release"), "release").unwrap();
    let next = provider.request_showing(|| tui.screen());
    let context = next.body["messages"].to_string();
    assert!(context.contains("TOOL_SURVIVED"), "{context}");
    assert!(
        context.contains("Process completed, exit code 0"),
        "{context}"
    );
    assert_eq!(context.matches(STEERING).count(), 1, "{context}");
    next.text("Steering applied without interrupting work.");
    let settled = tui.wait_until(
        |screen| screen.contains("Steering applied without") && !screen.contains("Esc: interrupt"),
        "ordinary steering settled",
    );
    println!("=== ordinary settled ===\n{settled}");
    assert!(!settled.contains("Interrupted"), "{settled}");
    assert!(!settled.contains("↳ queued"), "{settled}");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn bracketed_multiline_paste_stays_in_the_composer() {
    multiline_paste_stays_in_the_composer(true, "First pasted line.\nSecond pasted line.");
}

#[test]
fn raw_multiline_paste_stays_in_the_composer() {
    multiline_paste_stays_in_the_composer(false, "First pasted line.\nSecond pasted line.");
}

#[test]
fn raw_multiline_paste_with_one_character_first_line_stays_in_the_composer() {
    multiline_paste_stays_in_the_composer(false, "a\nb");
}

#[test]
fn raw_multiline_paste_with_two_character_first_line_stays_in_the_composer() {
    multiline_paste_stays_in_the_composer(false, "ab\nc");
}

fn multiline_paste_stays_in_the_composer(bracketed: bool, text: &str) {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    tui.wait_for_screen("offline");
    let (first, second) = text.split_once('\n').unwrap();
    let bytes = if bracketed {
        format!("\x1b[200~{text}\x1b[201~")
    } else {
        text.replace('\n', "\r")
    };
    tui.send(bytes.as_bytes());
    let screen = tui.wait_until(
        |screen| {
            screen.contains(&format!("│ > {second}")) || screen.contains(&format!("│   {second}"))
        },
        "second pasted line",
    );
    println!("=== bracketed={bracketed} paste ===\n{screen}");
    provider.assert_no_request();
    assert!(screen.contains(&format!("│ > {first}")), "{screen}");
    tui.send(ENTER);
    let request = provider.request_showing(|| tui.screen());
    let context = request.body["messages"].to_string();
    assert!(context.contains(&text.replace('\n', "\\n")), "{context}");
    request.text("Paste received.");
    tui.wait_until(
        |screen| screen.contains("Paste received.") && !screen.contains("Esc: interrupt"),
        "paste settled",
    );
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    assert_durable_session_invariants(&sandbox);
}

fn rows(screen: &str) -> Vec<&str> {
    screen.lines().map(str::trim_end).collect()
}

fn row_of(screen: &str, needle: &str) -> usize {
    screen
        .lines()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("missing {needle:?}:\n{screen}"))
}

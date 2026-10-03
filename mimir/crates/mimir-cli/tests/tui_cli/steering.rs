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

fn rows(screen: &str) -> Vec<&str> {
    screen.lines().map(str::trim_end).collect()
}

fn row_of(screen: &str, needle: &str) -> usize {
    screen
        .lines()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("missing {needle:?}:\n{screen}"))
}

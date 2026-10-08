use super::{
    process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants},
    provider::ProviderServer,
};
use serde_json::json;

#[test]
fn ctrl_t_current_workflow_scrolls_inline_at_normal_and_narrow_widths() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 24, 80);
    tui.wait_for_screen("offline");
    tui.type_text("Publish the workflow.");
    tui.send(ENTER);
    let items = [
        "completed", "in_progress", "pending", "failed", "cancelled",
        "pending", "in_progress", "completed", "pending", "pending",
    ].into_iter().enumerate().map(|(index, status)| json!({
        "step": format!("Task{:02} 界 café label reaches its full ending tail{:02}", index + 1, index + 1),
        "active_form": format!("Working{:02} 界 café label reaches its full ending tail{:02}", index + 1, index + 1),
        "status": status,
        "blocked_by": if index == 8 { vec![2, 7] } else { vec![] },
    })).collect::<Vec<_>>();
    provider.request_showing(|| tui.screen()).tool(
        "workflow",
        "update_status",
        &json!({"items": items}),
    );
    provider
        .request_showing(|| tui.screen())
        .text("Response remains in this transcript.");
    let normal = tui.wait_until(
        |screen| screen.contains("Response remains") && !screen.contains("Esc: interrupt"),
        "settled workflow response",
    );
    assert!(!normal.contains("Current workflow"));
    println!("=== normal compact workflow ===\n{normal}");

    tui.send(b"\x14");
    for cols in [80, 40] {
        tui.resize(24, cols);
        tui.send(b"\x1b[H");
        let mut page = tui.wait_until(
            |screen| screen.contains("Transcript for the latest response"),
            "existing Ctrl+T response expansion",
        );
        let mut pages = page.clone();
        let mut workflow = String::new();
        println!("=== workflow at {cols} columns, top ===\n{page}");
        for index in 0..20 {
            if let Some((_, tasks)) = page.split_once("Current workflow") {
                workflow.push_str(tasks);
            } else if !workflow.is_empty() {
                workflow.push_str(&page);
            }
            if workflow.contains("tail10") {
                break;
            }
            tui.send(b"\x1b[6~");
            page = tui.wait_until(|screen| screen != page, "workflow page scroll");
            println!("=== workflow at {cols} columns, page {index} ===\n{page}");
            pages.push_str(&page);
        }
        for index in 1..=10 {
            assert!(
                workflow.contains(&format!("tail{index:02}")),
                "unreachable current label ending at {cols} columns:\n{workflow}"
            );
        }
        assert!(workflow.contains("Working02"));
        assert!(workflow.contains("Working07"));
        let collapsed = workflow
            .chars()
            .filter(|ch| !ch.is_whitespace())
            .collect::<String>();
        assert!(collapsed.contains("blockedby#2,#7"), "{workflow}");
        assert!(
            pages.contains("Response remains"),
            "response was replaced: {pages}"
        );
        assert!(
            pages.contains("Esc to exit"),
            "existing expansion controls missing: {pages}"
        );
    }
    tui.send(b"\x1b");
    let restored = tui.wait_until(
        |screen| !screen.contains("Current workflow") && screen.contains("? keymaps"),
        "Escape restores normal transcript",
    );
    println!("=== after Escape ===\n{restored}");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_durable_session_invariants(&sandbox);
    provider.assert_no_request();
}

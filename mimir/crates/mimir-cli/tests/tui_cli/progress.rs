use super::{
    process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants},
    provider::ProviderServer,
};
use serde_json::json;
use std::fmt::Write as _;

#[test]
fn thinking_to_thought_keeps_terminal_history_rows() {
    for cols in [80, 40] {
        let provider = ProviderServer::start();
        let sandbox = ProcessSandbox::offline(provider.base_url());
        let mut tui = PtyProcess::spawn(&sandbox, &[], 24, cols);
        tui.wait_for_screen("offline");
        tui.type_text("Remember these rows.");
        tui.send(ENTER);
        provider
            .request_showing(|| tui.screen())
            .text("History alpha\n\nHistory beta\n\nHistory gamma");
        tui.wait_until(
            |screen| screen.contains("History gamma") && !screen.contains("Esc: interrupt"),
            "committed history fixture",
        );
        tui.type_text("Think about the fixture.");
        tui.send(ENTER);
        let stream = provider.request_showing(|| tui.screen()).begin_stream();
        stream.send(format!(
            "data: {}\n\n",
            json!({"choices": [{"delta": {"reasoning_content": "Checking the fixture."}, "finish_reason": null}]})
        )).unwrap();
        let active = tui.wait_until(
            |screen| screen.contains("Thinking..."),
            "live thinking frame",
        );
        stream
            .send(format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            ))
            .unwrap();
        drop(stream);
        let completed = tui.wait_until(
            |screen| screen.contains("Thought for") && !screen.contains("Esc: interrupt"),
            "settled thinking-only response",
        );
        let row_of =
            |screen: &str, text: &str| screen.lines().position(|line| line.contains(text)).unwrap();
        assert_eq!(
            row_of(&active, "Thinking..."),
            row_of(&completed, "Thought for")
        );
        for text in ["History alpha", "History beta", "History gamma"] {
            assert_eq!(
                row_of(&active, text),
                row_of(&completed, text),
                "{text} moved at {cols} columns\n{active}\n{completed}"
            );
        }
        println!("=== thinking {cols}x24 ===\n{active}\n=== thought {cols}x24 ===\n{completed}");
        tui.send(CTRL_C);
        tui.send(CTRL_C);
        tui.finish();
        assert_durable_session_invariants(&sandbox);
        provider.assert_no_request();
    }
}

#[test]
fn escape_closes_scrolled_transcripts_with_mouse_selection() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 24, 80);
    tui.wait_for_screen("offline");
    tui.type_text("Show the scrolling fixture.");
    tui.send(ENTER);
    let mut answer = String::new();
    for index in 0..70 {
        writeln!(answer, "- Transcript line {index:02}").unwrap();
    }
    provider.request_showing(|| tui.screen()).text(&answer);
    tui.wait_until(
        |screen| screen.contains("Transcript line 69") && !screen.contains("Esc: interrupt"),
        "settled scrolling fixture",
    );

    for cols in [80, 40] {
        tui.resize(24, cols);
        for full_session in [false, true] {
            tui.send(b"\x14");
            tui.wait_for_screen("Esc to exit");
            if full_session {
                tui.send(b"\x0e");
            }
            tui.send(b"\x1b[H");
            let top = tui.wait_until(
                |screen| {
                    screen.contains("Transcript line 00")
                        && screen.contains(if full_session {
                            "Transcript for the current session"
                        } else {
                            "Transcript for the latest response"
                        })
                },
                "expanded transcript header and first fixture line",
            );
            assert!(top.contains("Esc to exit"), "{top}");
            // A mouse press leaves a selection active; paging still belongs to
            // the transcript, and Escape must close it in one press.
            tui.send(b"\x1b[<0;8;6M");
            tui.send(b"\x1b[6~");
            tui.wait_until(
                |screen| !screen.contains("Transcript line 00"),
                "scrolled expanded transcript",
            );
            tui.send(b"\x1b");
            let closed = tui.wait_until(
                |screen| screen.contains("Ask anything") && !screen.contains("Esc to exit"),
                "one Escape closes the scrolled transcript and selection",
            );
            assert!(closed.contains("Transcript line 69"), "{closed}");
        }
    }
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    assert_durable_session_invariants(&sandbox);
    provider.assert_no_request();
}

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

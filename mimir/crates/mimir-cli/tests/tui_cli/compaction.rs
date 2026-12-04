use serde_json::{Value, json};

use super::{
    process::{
        CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants,
        canonical_session_files,
    },
    provider::{ProviderRequest, ProviderServer},
};

const ESC: &[u8] = b"\x1b";
const CHANGED: &str = "Session changed while compressing context.";
const APPLIED: &str = "Manual context compressed";
const SUMMARY: &str = "Summary of the interrupted work.";

/// A summary reply in the format the checkpoint narrative parser accepts.
fn summary_reply() -> String {
    format!(
        "## CONVERSATION SUMMARY\n{SUMMARY}\n\n## DISCOVERIES FOR FUTURE STEPS\n- The second turn was interrupted."
    )
}

/// Whether a provider request still replays the raw completed exchange.
fn replays_raw_history(messages: &Value) -> bool {
    messages
        .as_array()
        .unwrap()
        .iter()
        .any(|message| message["role"] == "assistant" || message["content"] == "First answer.")
}

fn sse(delta: &Value) -> String {
    format!(
        "data: {}\n\n",
        json!({"choices":[{"delta":delta,"finish_reason":null}]})
    )
}

fn journal_path(sandbox: &ProcessSandbox) -> std::path::PathBuf {
    let files = canonical_session_files(sandbox);
    assert_eq!(files.len(), 1, "{files:?}");
    files[0].clone()
}

fn records(sandbox: &ProcessSandbox) -> Vec<Value> {
    std::fs::read_to_string(journal_path(sandbox))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Completes one turn, interrupts the next one mid-stream, and starts
/// `/compact`, returning its held summary request.
fn interrupt_then_compact(
    provider: &ProviderServer,
    tui: &mut PtyProcess,
) -> (ProviderRequest, std::sync::mpsc::Sender<String>) {
    tui.wait_for_screen("offline");
    tui.type_text("First request.");
    tui.send(ENTER);
    provider
        .request_showing(|| tui.screen())
        .text("First answer.");
    tui.wait_until(
        |screen| screen.contains("First answer.") && !screen.contains("Esc: interrupt"),
        "first turn settles",
    );

    tui.type_text("Second request.");
    tui.send(ENTER);
    let stream = provider.request_showing(|| tui.screen()).begin_stream();
    stream
        .send(sse(&json!({"content":"Partial second"})))
        .unwrap();
    tui.wait_for_screen("Partial second");
    tui.send(ESC);
    tui.wait_until(
        |screen| !screen.contains("Esc: interrupt"),
        "midstream interrupt settles",
    );

    tui.type_text("/compact");
    tui.send(ENTER);
    let summary = provider.request_showing(|| tui.screen());
    assert!(
        summary.body.to_string().contains("Partial second"),
        "summary request should cover the interrupted turn: {}",
        summary.body
    );
    // The interrupted stream stays open until the test ends; cancellation, not
    // the provider closing the socket, is what settled the turn.
    (summary, stream)
}

#[test]
fn compact_after_a_midstream_interrupt_applies_and_carries_into_the_next_turn() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    let (summary, _stream) = interrupt_then_compact(&provider, &mut tui);
    // Input cannot be queued here: the composer disables sending while compressing.
    tui.wait_for_screen("send disabled");
    summary.text(&summary_reply());
    let applied = tui.wait_until(
        |screen| screen.contains(APPLIED) || screen.contains(CHANGED),
        "manual compaction settles",
    );
    println!("=== applied ===\n{applied}");
    assert!(applied.contains(APPLIED), "{applied}");
    // The notice renders before the compression request settles.
    tui.wait_until(
        |screen| !screen.contains("send disabled"),
        "compression request settles",
    );

    tui.type_text("Next request.");
    tui.send(ENTER);
    let next = provider.request_showing(|| tui.screen());
    let context = next.body["messages"].to_string();
    assert!(context.contains(SUMMARY), "{context}");
    assert!(!replays_raw_history(&next.body["messages"]), "{context}");
    next.text("Next answer.");
    tui.wait_until(
        |screen| screen.contains("Next answer.") && !screen.contains("Esc: interrupt"),
        "next turn settles",
    );
    let journal = records(&sandbox);
    assert_eq!(
        journal
            .iter()
            .filter(|record| record["type"] == "compaction")
            .count(),
        1
    );
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn compact_reports_a_concurrent_history_edit_instead_of_hiding_it() {
    const EXTERNAL: &str = "Concurrent model-visible edit.";
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    let (summary, _stream) = interrupt_then_compact(&provider, &mut tui);

    // Another writer appends model-visible history after the checkpoint's
    // source revision. Applying the checkpoint on top would hide it.
    let journal = records(&sandbox);
    let mut edit = journal
        .iter()
        .find(|record| record["type"] == "message" && record["payload"]["role"] == "user")
        .expect("user message record")
        .clone();
    edit["id"] = json!("external-concurrent-edit");
    edit["parentId"] = journal.last().unwrap()["id"].clone();
    edit = serde_json::from_str(&edit.to_string().replace("First request.", EXTERNAL)).unwrap();
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(journal_path(&sandbox))
        .unwrap();
    std::io::Write::write_all(&mut file, format!("{edit}\n").as_bytes()).unwrap();
    drop(file);
    summary.text(&summary_reply());

    let changed = tui.wait_until(
        |screen| screen.contains(APPLIED) || screen.contains(CHANGED),
        "manual compaction settles",
    );
    println!("=== conflict ===\n{changed}");
    assert!(changed.contains(CHANGED), "{changed}");
    // The notice renders before the compression request settles; quitting
    // earlier would first cancel that request.
    tui.wait_until(
        |screen| !screen.contains("send disabled"),
        "compression request settles",
    );
    let journal = records(&sandbox);
    assert!(
        !journal.iter().any(|record| record["type"] == "compaction"),
        "conflicting checkpoint must not be applied"
    );
    assert!(
        journal
            .iter()
            .any(|record| record["id"] == "external-concurrent-edit"),
        "the concurrent edit is preserved"
    );
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
}

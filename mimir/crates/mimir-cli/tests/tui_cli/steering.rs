use super::{
    process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants},
    provider::ProviderServer,
};

const ESC: &[u8] = b"\x1b";
const STEERING: &str = "Steer toward the pending preview.";
const PENDING_TITLE: &str = "Messages to be submitted";

#[test]
fn goal_steering_waits_beside_the_composer_and_commits_once() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 16, 100);
    tui.wait_for_screen("offline");
    tui.type_text("/goal 30t Finish the steering check.");
    tui.send(ENTER);
    let first = provider.request_showing(|| tui.screen());
    tui.wait_until(|screen| screen.contains("Esc: interrupt"), "busy goal run");

    tui.type_text(STEERING);
    tui.send(ENTER);
    let pending = tui.wait_until(
        |screen| screen.contains(STEERING) && screen.contains(PENDING_TITLE),
        "pending steering beside the composer",
    );
    assert_eq!(pending.matches(STEERING).count(), 1, "{pending}");
    let pending_row = row_of(&pending, STEERING);
    let status_row = row_of(&pending, "Goal · Working");
    assert_eq!(pending_row + 1, status_row, "{pending}");
    assert!(pending.contains(PENDING_TITLE), "{pending}");
    assert!(
        pending.contains("Esc to interrupt and send now"),
        "{pending}"
    );
    assert!(!pending.contains(&format!("> {STEERING}")), "{pending}");

    first.text("First answer.");
    let second = provider.request_showing(|| tui.screen());
    let delivered = tui.wait_until(
        |screen| screen.contains(&format!("> {STEERING}")) && !screen.contains(PENDING_TITLE),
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
    assert!(!settled.contains(PENDING_TITLE), "{settled}");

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
        |screen| screen.contains(STEERING) && screen.contains(PENDING_TITLE),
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
    assert!(!settled.contains(PENDING_TITLE), "{settled}");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn steering_during_reasoning_follows_the_tool_round_without_repeating_the_request() {
    const REQUEST: &str = "List the project files.";
    let sse = |delta: serde_json::Value, finish: Option<&str>| {
        format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":delta,"finish_reason":finish}]})
        )
    };
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    tui.wait_for_screen("offline");
    tui.type_text(REQUEST);
    tui.send(ENTER);
    let stream = provider.request_showing(|| tui.screen()).begin_stream();
    stream
        .send(sse(
            serde_json::json!({"reasoning_content":"Plan the listing."}),
            None,
        ))
        .unwrap();
    tui.type_text(STEERING);
    tui.send(ENTER);
    tui.wait_until(
        |screen| screen.contains(PENDING_TITLE),
        "steering pending while reasoning streams",
    );
    let call = serde_json::json!({"tool_calls":[{"index":0,"id":"list","type":"function",
        "function":{"name":"shell","arguments":serde_json::json!({"command":"echo listed"}).to_string()}}]});
    stream.send(sse(call, None)).unwrap();
    stream
        .send(sse(serde_json::json!({}), Some("tool_calls")))
        .unwrap();
    stream.send("data: [DONE]\n\n".into()).unwrap();
    drop(stream);

    let next = provider.request_showing(|| tui.screen());
    let messages = next.body["messages"].as_array().unwrap();
    let position = |predicate: &dyn Fn(&serde_json::Value) -> bool| {
        let found: Vec<_> = (0..messages.len())
            .filter(|&index| predicate(&messages[index]))
            .collect();
        assert_eq!(found.len(), 1, "{}", next.body["messages"]);
        found[0]
    };
    let text = |message: &serde_json::Value| message["content"].as_str().unwrap_or("").to_string();
    let request = position(&|m| text(m).contains(REQUEST));
    let call =
        position(&|m| m["role"] == "assistant" && m["reasoning_content"] == "Plan the listing.");
    let result = position(&|m| m["role"] == "tool" && text(m).contains("listed"));
    let steering = position(&|m| text(m).contains(STEERING));
    assert_eq!(messages[request]["role"], "user");
    assert_eq!(messages[steering]["role"], "user");
    assert!(text(&messages[steering]).contains("<real_time_follow_up>"));
    assert!(request < call && call < result && result < steering);
    next.text("Steering followed.");
    tui.wait_until(
        |screen| screen.contains("Steering followed.") && !screen.contains("Esc: interrupt"),
        "steered run settles",
    );
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn tab_queues_and_edit_latest_restores_only_the_ordinary_follow_up() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 24, 100);
    tui.wait_for_screen("offline");
    tui.type_text("Hold this turn.");
    tui.send(ENTER);
    let first = provider.request_showing(|| tui.screen());
    tui.type_text("Ordinary queued message.");
    tui.send(b"\t");
    let queued = tui.wait_until(
        |screen| {
            screen.contains("Queued follow-up inputs")
                && screen.contains("Ordinary queued message.")
        },
        "Tab creates an ordinary queue preview",
    );
    assert!(!queued.contains(PENDING_TITLE), "{queued}");
    assert!(!queued.contains("> Ordinary queued message."), "{queued}");
    tui.type_text(STEERING);
    tui.send(ENTER);
    let mixed = tui.wait_until(
        |screen| screen.contains(PENDING_TITLE) && screen.contains("Queued follow-up inputs"),
        "Enter steers without changing the ordinary queue",
    );
    assert!(mixed.contains(STEERING), "{mixed}");
    tui.send(b"\x1b[1;3A");
    let edited = tui.wait_until(
        |screen| {
            screen.contains("> Ordinary queued message.")
                && !screen.contains("Queued follow-up inputs")
        },
        "Alt+Up restores the ordinary message to the composer",
    );
    assert!(edited.contains(PENDING_TITLE), "{edited}");
    assert_eq!(edited.matches(STEERING).count(), 1, "{edited}");
    println!("=== mixed pending ===\n{mixed}\n=== editing queued ===\n{edited}");
    first.text("Held turn completed.");
    let next = provider.request_showing(|| tui.screen());
    let context = next.body["messages"].to_string();
    assert_eq!(context.matches(STEERING).count(), 1, "{context}");
    assert!(!context.contains("Ordinary queued message."), "{context}");
    next.text("Live steering delivered.");
    let settled = tui.wait_until(
        |screen| screen.contains("Live steering delivered.") && !screen.contains("Esc: interrupt"),
        "steering settles without submitting the withdrawn draft",
    );
    assert!(settled.contains("> Ordinary queued message."), "{settled}");
    tui.send(b"\x15");
    tui.wait_for_screen("Ask anything");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    assert_durable_session_invariants(&sandbox);
    provider.assert_no_request();
}

#[test]
fn escape_interrupts_and_sends_pending_steering_as_a_fresh_turn() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = PtyProcess::spawn(&sandbox, &[], 24, 100);
    tui.wait_for_screen("offline");
    tui.type_text("Hold the provider turn.");
    tui.send(ENTER);
    let first = provider.request_showing(|| tui.screen());
    tui.type_text(STEERING);
    tui.send(ENTER);
    tui.wait_until(
        |screen| screen.contains(PENDING_TITLE) && screen.contains(STEERING),
        "uncommitted live steering",
    );
    tui.send(ESC);
    // Replying to the older request after interruption must not paint a stale answer.
    first.text("STALE_CANCELLED_ANSWER");
    let next = provider.request_showing(|| tui.screen());
    let context = next.body["messages"].to_string();
    assert_eq!(context.matches(STEERING).count(), 1, "{context}");
    assert!(!context.contains("STALE_CANCELLED_ANSWER"), "{context}");
    next.text("Fresh steering answered.");
    let settled = tui.wait_until(
        |screen| screen.contains("Fresh steering answered.") && !screen.contains("Esc: interrupt"),
        "interrupted run settles and fresh steering completes",
    );
    assert!(!settled.contains(PENDING_TITLE), "{settled}");
    assert!(!settled.contains("STALE_CANCELLED_ANSWER"), "{settled}");
    assert_eq!(settled.matches(STEERING).count(), 1, "{settled}");
    println!("=== interrupt and send ===\n{settled}");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    assert_durable_session_invariants(&sandbox);
    provider.assert_no_request();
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

fn row_of(screen: &str, needle: &str) -> usize {
    screen
        .lines()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("missing {needle:?}:\n{screen}"))
}

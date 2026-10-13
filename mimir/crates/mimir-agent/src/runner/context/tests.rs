use super::visibility::sha256_hex;
use super::*;
use crate::Agent;
use mimir_tools::{FileChangeFile, FileChangeProfile, FileChangeStatus, ToolOutputProfile};
use mimir_types::{ContentBlock, Message};

fn tool_call_message(id: &str, name: &str) -> Message {
    Message::assistant_blocks(vec![ContentBlock::ToolCall {
        raw_arguments: None,
        invocation: None,
        id: id.to_string(),
        name: name.to_string(),
        arguments: serde_json::json!({}),
        provider_data: serde_json::Value::Null,
        provider_metadata: mimir_types::ProviderMetadata::default(),
    }])
}

fn file_change_details() -> serde_json::Value {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
        binary: false,
        partial: false,
        truncated: false,
        unavailable: false,
        complete: None,
        path: "src/lib.rs".to_string(),
        status: FileChangeStatus::Updated,
        additions: Some(1),
        deletions: Some(1),
        replacements: Some(1),
        hunks: Vec::new(),
    }))
    .write_to_details(&mut details);
    details
}

#[test]
fn generic_results_persist_hidden_context_visibility() {
    let mut details = serde_json::Value::Null;
    write_context_visibility_for_result(&mut details, "plain shell output");
    let visibility = context_visibility_from_details(&details).unwrap();
    assert_eq!(visibility.state, ContextVisibilityState::Hidden);
    assert!(visibility.source_spans.is_empty());
    assert_eq!(
        visibility.visible_fingerprint,
        Some(sha256_hex(b"plain shell output"))
    );
}

#[test]
fn file_change_results_persist_visible_row_spans() {
    let mut details = file_change_details();
    let content = "Edited src/lib.rs: replaced 1 occurrence at line 2 (+1, -1 lines).\n\n```text\n1\tfn old() {}\n2\tfn new() {}\n```";
    write_context_visibility_for_result(&mut details, content);
    let visibility = context_visibility_from_details(&details).unwrap();
    assert_eq!(visibility.state, ContextVisibilityState::Full);
    assert_eq!(visibility.source_spans.len(), 1);
    assert_eq!(visibility.source_spans[0].path, "src/lib.rs");
}

#[test]
fn compacted_file_change_results_persist_hidden_context_visibility() {
    let mut details = file_change_details();
    write_context_visibility_for_result(&mut details, "File changes compacted: src/lib.rs.");
    let visibility = context_visibility_from_details(&details).unwrap();
    assert_eq!(visibility.state, ContextVisibilityState::Hidden);
    assert!(visibility.source_spans.is_empty());
}

#[test]
fn framing_does_not_rewrite_persisted_tool_messages() {
    let agent = Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .build()
        .unwrap();
    for line_count in [10, 500, 5_000] {
        use std::fmt::Write as _;
        let content = (0..line_count).fold(String::new(), |mut text, line| {
            writeln!(text, "{line}\tline {line}").unwrap();
            text
        });
        let messages = vec![
            tool_call_message("read-1", mimir_tools::tool_names::READ_FILE),
            Message::tool_result(
                "read-1",
                mimir_tools::tool_names::READ_FILE,
                content.clone(),
                false,
            ),
        ];
        *agent.conversation.messages.lock() = messages.clone();
        let framed = ContextManager::frame_messages(messages.clone());
        assert_eq!(framed, messages);
        assert_eq!(*agent.conversation.messages.lock(), messages);
        assert_eq!(
            framed[1].as_tool_result().unwrap().display_content_text(),
            content
        );
    }
}

#[test]
fn provider_request_and_analysis_use_repaired_history() {
    let agent = Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .build()
        .unwrap();
    let history = vec![
        Message::tool_result("orphan", "shell", "orphaned", false),
        tool_call_message("missing", "shell"),
    ];
    *agent.conversation.messages.lock() = history.clone();
    let frame = ContextManager::new(&agent)
        .build_request(
            &[],
            agent.mode(),
            None,
            &crate::ExecutionController::new(None),
        )
        .unwrap();
    let request = frame.request_bundle.request;
    assert_eq!(request.messages.len(), 3);
    assert_eq!(
        request.messages[..2],
        [
            tool_call_message("missing", "shell"),
            Message::tool_result(
                "missing",
                "shell",
                "Tool result unavailable after context repair.",
                true,
            ),
        ]
    );
    assert_eq!(*agent.conversation.messages.lock(), history);
    let prefix_tokens = u64::try_from(request.instructions.stable.unwrap().len())
        .unwrap()
        .div_ceil(4);
    let runtime_tokens = u64::try_from(request.messages[2].model_text().len())
        .unwrap()
        .div_ceil(4);
    assert_eq!(
        [
            frame.analysis.system_prompt_tokens,
            frame.analysis.tool_definitions_tokens,
            frame.analysis.conversation_history_tokens,
            frame.analysis.tool_results_tokens,
            frame.analysis.attachments_tokens,
            frame.analysis.total_tokens,
        ],
        [
            prefix_tokens,
            1,
            runtime_tokens + 1,
            12,
            0,
            prefix_tokens + runtime_tokens + 14
        ]
    );
}

use super::visibility::sha256_hex;
use super::*;
use crate::Agent;
use async_trait::async_trait;
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_tools::{FileChangeFile, FileChangeStatus, FileReadProfile};
use cersei_tools::{
    FileChangeProfile, FileReadEntry, RetrievalAnchor, RetrievalProfile, ToolOutputProfile,
};
use cersei_types::{ContentBlock, Message, ToolResultContent};

struct NoopProvider {
    context_window: u64,
}

#[async_trait]
impl Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
        unreachable!("context tests never call the provider")
    }
}

fn agent(context_window: u64) -> Agent {
    Agent::builder()
        .provider(NoopProvider { context_window })
        .build_sync()
        .expect("agent should build")
}

fn frame(messages: Vec<Message>) -> (Vec<Message>, ContextFrameOutcome) {
    ContextManager::frame_messages(messages)
}

fn source_lines(line_count: u64) -> String {
    (1..=line_count)
        .map(|line| format!("Anchor§line {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn read_message(
    tool_call_id: &str,
    path: &str,
    start_line: u64,
    end_line: u64,
    include_anchors: bool,
    content: String,
) -> Message {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: path.to_string(),
            include_anchors,
            file_hash: "file-hash".to_string(),
            start_line: Some(start_line),
            end_line: Some(end_line),
            total_lines: end_line,
            lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
            requested_start_line: Some(start_line),
            requested_end_line: Some(end_line),
            content_fingerprint: sha256_hex(content.as_bytes()),
        }],
        content_fingerprint: sha256_hex(content.as_bytes()),
    })
    .write_to_details(&mut details);
    Message::tool_result_with_details(
        tool_call_id,
        cersei_tools::tool_names::READ_FILE,
        ToolResultContent::Text(content),
        false,
        details,
    )
}

fn full_read_message(
    tool_call_id: &str,
    path: &str,
    include_anchors: bool,
    content: String,
) -> Message {
    let line_count = u64::try_from(content.lines().count()).unwrap_or(u64::MAX);
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: path.to_string(),
            include_anchors,
            file_hash: "file-hash".to_string(),
            start_line: Some(1),
            end_line: Some(line_count),
            total_lines: line_count,
            lines_returned: line_count,
            requested_start_line: None,
            requested_end_line: None,
            content_fingerprint: sha256_hex(content.as_bytes()),
        }],
        content_fingerprint: sha256_hex(content.as_bytes()),
    })
    .write_to_details(&mut details);
    Message::tool_result_with_details(
        tool_call_id,
        cersei_tools::tool_names::READ_FILE,
        ToolResultContent::Text(content),
        false,
        details,
    )
}

fn grep_message(tool_call_id: &str, path: &str, content: String) -> Message {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: format!("pattern=\"needle\"; path=\"{path}\""),
        total: Some(1),
        shown: Some(1),
        anchors: vec![RetrievalAnchor {
            label: Some(format!("{path}:1")),
            read_path: Some(path.to_string()),
            start_line: Some(1),
            end_line: Some(1),
        }],
    })
    .write_to_details(&mut details);
    Message::tool_result_with_details(
        tool_call_id,
        cersei_tools::tool_names::GREP,
        ToolResultContent::Text(content),
        false,
        details,
    )
}

fn tool_call_message(id: &str, name: &str) -> Message {
    Message::assistant_blocks(vec![ContentBlock::ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        arguments: serde_json::json!({}),
        provider_data: serde_json::Value::Null,
    }])
}

#[test]
fn generic_results_persist_hidden_context_visibility() {
    let mut details = serde_json::Value::Null;

    write_context_visibility_for_result(&mut details, "plain shell output");

    let visibility =
        context_visibility_from_details(&details).expect("context visibility should be written");
    assert_eq!(visibility.state, ContextVisibilityState::Hidden);
    assert!(visibility.source_spans.is_empty());
    assert!(!visibility.anchors_available);
    assert_eq!(
        visibility.visible_fingerprint,
        Some(sha256_hex("plain shell output".as_bytes()))
    );
}

#[test]
fn file_change_results_persist_visible_anchor_spans() {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![FileChangeFile {
            path: "src/lib.rs".to_string(),
            status: FileChangeStatus::Updated,
            additions: 1,
            deletions: 1,
            replacements: Some(1),
            hunks: Vec::new(),
        }],
    })
    .write_to_details(&mut details);
    let content = "Applied 1/1 edit(s) successfully (+1, -1 lines). NOTE the UPDATED anchors below.\n\nsrc/lib.rs\n```text\nAnchor§new\n```";

    write_context_visibility_for_result(&mut details, content);

    let visibility =
        context_visibility_from_details(&details).expect("context visibility should be written");
    assert_eq!(visibility.state, ContextVisibilityState::Full);
    assert!(visibility.anchors_available);
    assert_eq!(visibility.source_spans.len(), 1);
    assert_eq!(visibility.source_spans[0].path, "src/lib.rs");
    assert!(visibility.source_spans[0].anchors_available);
}

#[test]
fn compacted_file_change_results_persist_hidden_context_visibility() {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![FileChangeFile {
            path: "src/lib.rs".to_string(),
            status: FileChangeStatus::Updated,
            additions: 1,
            deletions: 1,
            replacements: Some(1),
            hunks: Vec::new(),
        }],
    })
    .write_to_details(&mut details);
    let content = "File changes compacted: 1 file(s), src/lib.rs.\nRecovery: inspect the changed file paths if the contents are needed again.";

    write_context_visibility_for_result(&mut details, content);

    let visibility =
        context_visibility_from_details(&details).expect("context visibility should be written");
    assert_eq!(visibility.state, ContextVisibilityState::Hidden);
    assert!(visibility.source_spans.is_empty());
    assert!(!visibility.anchors_available);
}

#[test]
fn ranged_reads_up_to_500_lines_remain_visible() {
    let content = source_lines(500);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 500, true, content.clone()),
    ];

    let (framed, outcome) = frame(messages);

    let result = find_tool_result(&framed, "read-1");
    assert_eq!(result.display_content_text(), content);
    assert_eq!(outcome.visible_anchored_reads.len(), 1);
}

#[test]
fn full_file_reads_are_visible_for_anchor_tracking() {
    let content = source_lines(10);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        full_read_message("read-1", "src/lib.rs", true, content),
    ];

    let (_framed, outcome) = frame(messages);

    assert_eq!(outcome.visible_anchored_reads.len(), 1);
    assert_eq!(outcome.visible_anchored_reads[0].path, "src/lib.rs");
}

#[test]
fn framing_does_not_rewrite_persisted_tool_messages() {
    let agent = agent(128_000);
    let content = source_lines(5_000);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
    ];
    *agent.conversation.messages.lock() = messages.clone();

    let (framed, _outcome) = ContextManager::frame_messages(messages.clone());

    let framed_result = find_tool_result(&framed, "read-1");
    assert_eq!(framed_result.display_content_text(), content);

    let persisted = agent.conversation.messages.lock();
    assert_eq!(persisted.as_slice(), messages.as_slice());
    let persisted_result = find_tool_result(&persisted, "read-1");
    assert_eq!(persisted_result.display_content_text(), content);
    assert!(context_visibility_from_details(&persisted_result.details).is_none());
}

#[test]
fn visible_source_exposes_anchor_words() {
    let content = source_lines(10);

    let (_framed, outcome) = frame(vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 10, true, content),
    ]);

    assert_eq!(outcome.visible_anchored_reads.len(), 1);
    assert!(
        outcome.visible_anchored_reads[0]
            .anchor_words
            .contains("Anchor")
    );
}

#[test]
fn anchored_grep_retrievals_are_visible_for_anchor_tracking() {
    let content = "--- src/lib.rs ---\n[Lines: 1-1 of 1]\nAnchor§fn needle() {}".to_string();

    let (_framed, outcome) = frame(vec![
        tool_call_message("grep-1", cersei_tools::tool_names::GREP),
        grep_message("grep-1", "src/lib.rs", content),
    ]);

    assert_eq!(outcome.visible_anchored_reads.len(), 1);
    assert_eq!(outcome.visible_anchored_reads[0].path, "src/lib.rs");
    assert!(
        outcome.visible_anchored_reads[0]
            .anchor_words
            .contains("Anchor")
    );
}

#[test]
fn corrupt_history_is_repaired_before_provider_request() {
    let messages = vec![
        Message::tool_result("orphan", "shell", "orphaned", false),
        tool_call_message("missing", "shell"),
    ];

    let (framed, _outcome) = frame(messages);

    assert!(
        framed
            .iter()
            .filter_map(Message::as_tool_result)
            .all(|result| result.tool_call_id != "orphan")
    );
    let repaired = find_tool_result(&framed, "missing");
    assert!(repaired.is_error);
}

fn find_tool_result<'a>(
    messages: &'a [Message],
    tool_call_id: &str,
) -> &'a cersei_types::ToolResultMessage {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .find(|result| result.tool_call_id == tool_call_id)
        .expect("tool result should exist")
}

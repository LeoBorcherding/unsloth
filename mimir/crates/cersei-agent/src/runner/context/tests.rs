use super::visibility::sha256_hex;
use super::*;
use crate::Agent;
use async_trait::async_trait;
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_tools::{
    FileChangeFile, FileChangeStatus, FileReadProfile, RetrievalAnchor, RetrievalProfile,
};
use cersei_tools::{FileChangeProfile, FileReadEntry, ToolOutputProfile};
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

fn agent(context_window: u64, tool_result_budget: usize) -> Agent {
    Agent::builder()
        .provider(NoopProvider { context_window })
        .tool_result_budget(tool_result_budget)
        .build_sync()
        .expect("agent should build")
}

fn frame(agent: &Agent, messages: Vec<Message>) -> (Vec<Message>, ContextFrameOutcome) {
    ContextManager::new(agent).frame_messages(messages, agent.provider.context_window("noop"))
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

fn full_read_message_with_profile_content(
    tool_call_id: &str,
    path: &str,
    include_anchors: bool,
    profile_content: &str,
    visible_content: String,
) -> Message {
    let line_count = u64::try_from(profile_content.lines().count()).unwrap_or(u64::MAX);
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: path.to_string(),
            include_anchors,
            start_line: Some(1),
            end_line: Some(line_count),
            total_lines: line_count,
            lines_returned: line_count,
            requested_start_line: None,
            requested_end_line: None,
            content_fingerprint: sha256_hex(profile_content.as_bytes()),
        }],
        content_fingerprint: sha256_hex(profile_content.as_bytes()),
    })
    .write_to_details(&mut details);
    Message::tool_result_with_details(
        tool_call_id,
        cersei_tools::tool_names::READ_FILE,
        ToolResultContent::Text(visible_content),
        false,
        details,
    )
}

fn read_message_with_profile_content(
    tool_call_id: &str,
    path: &str,
    start_line: u64,
    end_line: u64,
    include_anchors: bool,
    profile_content: &str,
    visible_content: String,
) -> Message {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: path.to_string(),
            include_anchors,
            start_line: Some(start_line),
            end_line: Some(end_line),
            total_lines: end_line,
            lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
            requested_start_line: Some(start_line),
            requested_end_line: Some(end_line),
            content_fingerprint: sha256_hex(profile_content.as_bytes()),
        }],
        content_fingerprint: sha256_hex(profile_content.as_bytes()),
    })
    .write_to_details(&mut details);
    Message::tool_result_with_details(
        tool_call_id,
        cersei_tools::tool_names::READ_FILE,
        ToolResultContent::Text(visible_content),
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
    let agent = agent(128_000, usize::MAX);
    let content = source_lines(500);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 500, true, content.clone()),
    ];

    let (framed, outcome) = frame(&agent, messages);

    let result = find_tool_result(&framed, "read-1");
    assert_eq!(result.display_content_text(), content);
    assert!(outcome.compactions.is_empty());
    assert_eq!(outcome.visible_anchored_reads.len(), 1);
}

#[test]
fn fully_visible_full_file_reads_are_reported_for_hash_suppression() {
    let agent = agent(128_000, usize::MAX);
    let content = source_lines(10);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        full_read_message("read-1", "src/lib.rs", true, content),
    ];

    let (_framed, outcome) = frame(&agent, messages);

    assert_eq!(outcome.visible_full_file_reads.len(), 1);
    assert_eq!(outcome.visible_full_file_reads[0].path, "src/lib.rs");
    assert!(outcome.visible_full_file_reads[0].include_anchors);
}

#[test]
fn previewed_full_file_reads_are_not_reported_for_hash_suppression() {
    let agent = agent(128_000, usize::MAX);
    let full_content = source_lines(500);
    let preview_content = source_lines(10);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        full_read_message_with_profile_content(
            "read-1",
            "src/lib.rs",
            false,
            &full_content,
            preview_content,
        ),
    ];

    let (_framed, outcome) = frame(&agent, messages);

    assert!(outcome.visible_full_file_reads.is_empty());
}

#[test]
fn source_cap_scales_by_context_window() {
    let content = source_lines(5_000);
    let small_agent = agent(128_000, usize::MAX);
    let large_agent = agent(1_000_000, usize::MAX);

    let (small_frame, small_outcome) = frame(
        &small_agent,
        vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
        ],
    );
    let (large_frame, large_outcome) = frame(
        &large_agent,
        vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
        ],
    );

    assert!(
        find_tool_result(&small_frame, "read-1")
            .display_content_text()
            .contains("source lines omitted for context")
    );
    assert!(
        small_outcome
            .compactions
            .iter()
            .any(|compaction| compaction.strategy == "source-preview-cap")
    );
    assert_eq!(
        find_tool_result(&large_frame, "read-1").display_content_text(),
        content
    );
    assert!(large_outcome.compactions.is_empty());
}

#[test]
fn oversized_source_preview_records_visible_spans_and_omissions() {
    let agent = agent(128_000, usize::MAX);
    let content = source_lines(5_000);

    let (framed, _outcome) = frame(
        &agent,
        vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 5_000, true, content),
        ],
    );

    let result = find_tool_result(&framed, "read-1");
    let visibility = context_visibility_from_details(&result.details).expect("context visibility");
    assert_eq!(visibility.state, ContextVisibilityState::Preview);
    assert!(visibility.anchors_available);
    assert_eq!(visibility.source_spans.len(), 2);
    assert_eq!(visibility.omitted_ranges.len(), 1);
    assert_eq!(visibility.omitted_ranges[0].start_line, Some(81));
    assert_eq!(visibility.omitted_ranges[0].end_line, Some(4_920));
    assert!(
        result
            .display_content_text()
            .contains("\"include_anchors\":true")
    );
}

#[test]
fn framing_does_not_rewrite_persisted_tool_messages() {
    let agent = agent(128_000, usize::MAX);
    let content = source_lines(5_000);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
    ];
    *agent.conversation.messages.lock() = messages.clone();

    let manager = ContextManager::new(&agent);
    let (framed, _outcome) = manager.frame_messages(messages.clone(), 128_000);

    let framed_result = find_tool_result(&framed, "read-1");
    let framed_visibility =
        context_visibility_from_details(&framed_result.details).expect("framed visibility");
    assert_eq!(framed_visibility.state, ContextVisibilityState::Preview);
    assert!(framed_visibility.anchors_available);

    let persisted = agent.conversation.messages.lock();
    assert_eq!(persisted.as_slice(), messages.as_slice());
    let persisted_result = find_tool_result(&persisted, "read-1");
    assert_eq!(persisted_result.display_content_text(), content);
    assert!(context_visibility_from_details(&persisted_result.details).is_none());
}

#[test]
fn previewed_source_exposes_only_visible_anchor_words() {
    let agent = agent(128_000, usize::MAX);
    let full_content = source_lines(500);
    let preview_content = source_lines(10);

    let (framed, outcome) = frame(
        &agent,
        vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message_with_profile_content(
                "read-1",
                "src/lib.rs",
                1,
                500,
                true,
                &full_content,
                preview_content,
            ),
        ],
    );

    let result = find_tool_result(&framed, "read-1");
    let visibility = context_visibility_from_details(&result.details).expect("context visibility");
    assert_eq!(visibility.state, ContextVisibilityState::Preview);
    assert!(visibility.anchors_available);
    assert_eq!(visibility.source_spans.len(), 1);
    assert_eq!(visibility.source_spans[0].start_line, Some(1));
    assert_eq!(visibility.source_spans[0].end_line, Some(10));
    assert_eq!(outcome.visible_anchored_reads.len(), 1);
    assert!(
        outcome.visible_anchored_reads[0]
            .anchor_words
            .contains("Anchor")
    );
}

#[test]
fn latest_two_tool_rounds_survive_pruning_with_parallel_results() {
    let agent = agent(128_000, 1_000);
    let mut messages = vec![
        tool_call_message("old-shell", cersei_tools::tool_names::BASH),
        Message::tool_result(
            "old-shell",
            cersei_tools::tool_names::BASH,
            "old output ".repeat(2_000),
            false,
        ),
    ];
    messages.push(tool_call_message(
        "round-1-read",
        cersei_tools::tool_names::READ_FILE,
    ));
    messages.push(read_message(
        "round-1-read",
        "src/one.rs",
        1,
        2_000,
        true,
        source_lines(2_000),
    ));
    messages.push(Message::assistant_blocks(vec![
        ContentBlock::ToolCall {
            id: "round-2-a".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({}),
            provider_data: serde_json::Value::Null,
        },
        ContentBlock::ToolCall {
            id: "round-2-b".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({}),
            provider_data: serde_json::Value::Null,
        },
    ]));
    messages.push(read_message(
        "round-2-a",
        "src/two.rs",
        1,
        100,
        true,
        source_lines(100),
    ));
    messages.push(read_message(
        "round-2-b",
        "src/three.rs",
        1,
        100,
        true,
        source_lines(100),
    ));

    let (framed, _outcome) = frame(&agent, messages);

    let old = find_tool_result(&framed, "old-shell");
    assert!(
        old.display_content_text()
            .contains("hidden by context-frame budget pressure")
    );
    assert!(
        find_tool_result(&framed, "round-1-read")
            .display_content_text()
            .contains("line 2000")
    );
    assert!(
        find_tool_result(&framed, "round-2-a")
            .display_content_text()
            .contains("line 100")
    );
    assert!(
        find_tool_result(&framed, "round-2-b")
            .display_content_text()
            .contains("line 100")
    );
}

#[test]
fn hard_pressure_preserves_protected_visible_anchor() {
    let agent = agent(1, usize::MAX);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 3_000, true, source_lines(3_000)),
    ];

    let (framed, outcome) = frame(&agent, messages);

    let result = find_tool_result(&framed, "read-1");
    let visibility = context_visibility_from_details(&result.details).expect("context visibility");
    assert_eq!(visibility.state, ContextVisibilityState::Full);
    assert_eq!(outcome.visible_anchored_reads.len(), 1);
    assert!(outcome.compactions.is_empty());
}

#[test]
fn hard_pressure_preserves_latest_anchored_read_outside_latest_rounds() {
    let agent = agent(1, usize::MAX);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        read_message("read-1", "src/lib.rs", 1, 2_000, true, source_lines(2_000)),
        tool_call_message("shell-1", cersei_tools::tool_names::BASH),
        Message::tool_result("shell-1", cersei_tools::tool_names::BASH, "ok", false),
        tool_call_message("shell-2", cersei_tools::tool_names::BASH),
        Message::tool_result("shell-2", cersei_tools::tool_names::BASH, "ok", false),
    ];

    let (framed, outcome) = frame(&agent, messages);

    let result = find_tool_result(&framed, "read-1");
    let visibility = context_visibility_from_details(&result.details).expect("context visibility");
    assert_eq!(visibility.state, ContextVisibilityState::Full);
    assert_eq!(outcome.visible_anchored_reads.len(), 1);
}

#[test]
fn aggregate_pressure_hides_older_medium_generic_output() {
    let agent = agent(128_000, 50_000);
    let medium_output = "x".repeat(19_000);
    let messages = vec![
        tool_call_message("shell-1", cersei_tools::tool_names::BASH),
        Message::tool_result(
            "shell-1",
            cersei_tools::tool_names::BASH,
            medium_output.clone(),
            false,
        ),
        tool_call_message("shell-2", cersei_tools::tool_names::BASH),
        Message::tool_result(
            "shell-2",
            cersei_tools::tool_names::BASH,
            medium_output.clone(),
            false,
        ),
        tool_call_message("shell-3", cersei_tools::tool_names::BASH),
        Message::tool_result(
            "shell-3",
            cersei_tools::tool_names::BASH,
            medium_output,
            false,
        ),
    ];

    let (framed, outcome) = frame(&agent, messages);

    assert!(
        find_tool_result(&framed, "shell-1")
            .display_content_text()
            .contains("hidden by context-frame budget pressure")
    );
    assert_eq!(
        find_tool_result(&framed, "shell-2")
            .display_content_text()
            .len(),
        19_000
    );
    assert!(
        outcome
            .compactions
            .iter()
            .any(|compaction| compaction.tool_call_id.as_deref() == Some("shell-1"))
    );
}

#[test]
fn hard_pressure_hides_older_medium_generic_output() {
    let agent = agent(100, usize::MAX);
    let medium_output = "x".repeat(10_000);
    let messages = vec![
        tool_call_message("shell-1", cersei_tools::tool_names::BASH),
        Message::tool_result(
            "shell-1",
            cersei_tools::tool_names::BASH,
            medium_output,
            false,
        ),
        tool_call_message("shell-2", cersei_tools::tool_names::BASH),
        Message::tool_result("shell-2", cersei_tools::tool_names::BASH, "ok", false),
        tool_call_message("shell-3", cersei_tools::tool_names::BASH),
        Message::tool_result("shell-3", cersei_tools::tool_names::BASH, "ok", false),
    ];

    let (framed, outcome) = frame(&agent, messages);

    assert!(
        find_tool_result(&framed, "shell-1")
            .display_content_text()
            .contains("hidden by context-frame budget pressure")
    );
    assert!(
        outcome
            .compactions
            .iter()
            .any(|compaction| compaction.tool_call_id.as_deref() == Some("shell-1"))
    );
}

#[test]
fn pruned_file_change_visibility_is_hidden() {
    let agent = agent(128_000, 1_000);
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
    write_context_visibility_for_result(
        &mut details,
        "src/lib.rs\n```text\nAnchor§updated line\n```",
    );
    let messages = vec![
        tool_call_message("edit-1", cersei_tools::tool_names::EDIT_FILE),
        Message::tool_result_with_details(
            "edit-1",
            cersei_tools::tool_names::EDIT_FILE,
            ToolResultContent::Text("large edit output\n".repeat(500)),
            false,
            details,
        ),
        tool_call_message("shell-1", cersei_tools::tool_names::BASH),
        Message::tool_result("shell-1", cersei_tools::tool_names::BASH, "ok", false),
        tool_call_message("shell-2", cersei_tools::tool_names::BASH),
        Message::tool_result("shell-2", cersei_tools::tool_names::BASH, "ok", false),
    ];

    let (framed, _outcome) = frame(&agent, messages);

    let result = find_tool_result(&framed, "edit-1");
    let visibility = context_visibility_from_details(&result.details).expect("context visibility");
    assert_eq!(visibility.state, ContextVisibilityState::Hidden);
    assert!(!visibility.anchors_available);
    assert!(visibility.source_spans.is_empty());
}

#[test]
fn corrupt_history_is_repaired_before_provider_request() {
    let agent = agent(128_000, usize::MAX);
    let messages = vec![
        Message::tool_result("orphan", "bash", "orphaned", false),
        tool_call_message("missing", "bash"),
    ];

    let (framed, outcome) = frame(&agent, messages);

    assert!(
        framed
            .iter()
            .filter_map(Message::as_tool_result)
            .all(|result| result.tool_call_id != "orphan")
    );
    let repaired = find_tool_result(&framed, "missing");
    assert!(repaired.is_error);
    assert!(
        outcome
            .compactions
            .iter()
            .any(|compaction| compaction.strategy == "tool-round-repaired")
    );
}

#[test]
fn retrieval_pruning_keeps_structured_anchors() {
    let agent = agent(128_000, 500);
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: "pattern=\"ContextManager\"".to_string(),
        total: Some(20),
        shown: Some(10),
        anchors: vec![RetrievalAnchor {
            label: Some("ContextManager src/context.rs:10".to_string()),
            read_path: Some("src/context.rs".to_string()),
            start_line: Some(10),
            end_line: None,
        }],
    })
    .write_to_details(&mut details);
    let messages = vec![Message::tool_result_with_details(
        "search",
        cersei_tools::tool_names::GREP,
        ToolResultContent::Text("search result\n".repeat(2_000)),
        false,
        details,
    )];

    let (framed, _outcome) = frame(
        &agent,
        vec![
            tool_call_message("search", cersei_tools::tool_names::GREP),
            messages.into_iter().next().expect("search result"),
            tool_call_message("read-a", cersei_tools::tool_names::READ_FILE),
            read_message("read-a", "src/a.rs", 1, 20, true, source_lines(20)),
            tool_call_message("read-b", cersei_tools::tool_names::READ_FILE),
            read_message("read-b", "src/b.rs", 1, 20, true, source_lines(20)),
        ],
    );

    let search = find_tool_result(&framed, "search");
    assert!(search.display_content_text().contains("ContextManager"));
    assert!(
        search
            .display_content_text()
            .contains("read_file: src/context.rs:10")
    );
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

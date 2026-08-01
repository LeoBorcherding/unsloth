use super::visibility::sha256_hex;
use super::*;
use crate::Agent;
use async_trait::async_trait;
use cersei_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};
use cersei_tools::{FileChangeFile, FileChangeStatus, FileReadProfile};
use cersei_tools::{
    FileChangeProfile, FileReadEntry, RetrievalAnchor, RetrievalProfile, ToolOutputProfile,
};
use cersei_types::{ContentBlock, Message, ToolResultContent};

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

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

struct CountingProvider {
    cache_policy_calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Provider for CountingProvider {
    fn name(&self) -> &'static str {
        "counting"
    }

    fn context_window(&self, _: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.cache_policy_calls.fetch_add(1, Ordering::Relaxed);
        ProviderCacheHintPolicy::disabled()
    }

    async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
        unreachable!("context tests never call the provider")
    }
}

fn agent(context_window: u64) -> Agent {
    Agent::builder()
        .provider(NoopProvider { context_window })
        .build()
        .expect("agent should build")
}

fn frame(messages: Vec<Message>) -> (Vec<Message>, ContextFrameOutcome) {
    ContextManager::frame_messages(messages, std::path::Path::new("."))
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

fn file_change_message(tool_call_id: &str, path: &str, content: String) -> Message {
    let mut details = serde_json::Value::Null;
    ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
        complete: None,

        path: path.to_string(),
        status: FileChangeStatus::Updated,
        additions: 1,
        deletions: 1,
        replacements: Some(1),
        hunks: Vec::new(),
    }))
    .write_to_details(&mut details);
    Message::tool_result_with_details(
        tool_call_id,
        cersei_tools::tool_names::EDIT_FILE,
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

        provider_metadata: cersei_types::ProviderMetadata::default(),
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
            complete: None,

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
            complete: None,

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
    assert_eq!(outcome.ledger.visible_anchored_reads.len(), 1);
}

#[test]
fn full_file_reads_are_visible_for_anchor_tracking() {
    let content = source_lines(10);
    let messages = vec![
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        full_read_message("read-1", "src/lib.rs", true, content),
    ];

    let (_framed, outcome) = frame(messages);

    assert_eq!(outcome.ledger.visible_anchored_reads.len(), 1);
    assert_eq!(outcome.ledger.visible_anchored_reads[0].path, "src/lib.rs");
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

    let (framed, _outcome) =
        ContextManager::frame_messages(messages.clone(), &agent.runtime.working_dir);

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

    assert_eq!(outcome.ledger.visible_anchored_reads.len(), 1);
    assert!(
        outcome.ledger.visible_anchored_reads[0]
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

    assert_eq!(outcome.ledger.visible_anchored_reads.len(), 1);
    assert_eq!(outcome.ledger.visible_anchored_reads[0].path, "src/lib.rs");
    assert!(
        outcome.ledger.visible_anchored_reads[0]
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

#[test]
fn request_is_constructed_once_after_context_framing() {
    let cache_policy_calls = Arc::new(AtomicUsize::new(0));
    let agent = Agent::builder()
        .provider(CountingProvider {
            cache_policy_calls: Arc::clone(&cache_policy_calls),
        })
        .build()
        .expect("agent should build");
    let selection = crate::turn_mode::default_selection_for_session_mode(agent.mode())
        .resolve(crate::turn_mode::ModeSelectionOrigin::Default)
        .expect("default mode should resolve");

    let execution = crate::ExecutionController::new(None);

    ContextManager::new(&agent)
        .build_request(
            &[],
            selection,
            &execution,
            crate::turn_mode::tool_policy::ModelRequestKind::Ordinary,
        )
        .expect("request should build");

    assert_eq!(cache_policy_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn raw_observation_result_restores_anchor_authority_but_summary_alone_does_not() {
    let content = source_lines(3);
    let raw_result = full_read_message("read-1", "src/lib.rs", true, content);
    let observation_tail = vec![
        Message::system("compaction summary"),
        tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
        raw_result,
        Message::user("continue editing"),
    ];

    let (framed, observation_outcome) = frame(observation_tail.clone());
    assert_eq!(framed, observation_tail);
    assert!(
        observation_outcome
            .ledger
            .allowed_anchor_words("src/lib.rs", std::path::Path::new("."))
            .is_some_and(|words| words.contains("Anchor"))
    );

    let (_framed, dropped_outcome) = frame(vec![
        Message::system("compaction summary without raw tool results"),
        Message::user("continue editing"),
    ]);
    assert!(
        dropped_outcome
            .ledger
            .allowed_anchor_words("src/lib.rs", std::path::Path::new("."))
            .is_none()
    );
}
#[test]
fn reframe_replaces_anchor_authority_without_stale_union() {
    let working_dir = std::path::Path::new(".");
    let mut ledger = ContextLedger::from_messages(
        &[
            tool_call_message("read-old", cersei_tools::tool_names::READ_FILE),
            full_read_message("read-old", "src/old.rs", true, "Old§old".to_string()),
        ],
        working_dir,
    );
    assert!(
        ledger
            .allowed_anchor_words("src/old.rs", working_dir)
            .is_some()
    );

    ledger.replace_from_messages(
        &[
            tool_call_message("read-new", cersei_tools::tool_names::READ_FILE),
            full_read_message("read-new", "src/new.rs", true, "New§new".to_string()),
        ],
        working_dir,
    );

    assert!(
        ledger
            .allowed_anchor_words("src/old.rs", working_dir)
            .is_none()
    );
    assert!(
        ledger
            .allowed_anchor_words("src/new.rs", working_dir)
            .is_some_and(|words| words.contains("New"))
    );
}

#[test]
fn same_round_file_change_blocks_stale_read_authority_in_either_model_order() {
    let working_dir = std::path::Path::new(".");
    let mut read = full_read_message("read-1", "src/lib.rs", true, "Stale§before".to_string());
    let mut edit = file_change_message(
        "edit-1",
        "src/lib.rs",
        "Applied 1/1 edit(s) successfully (+1, -1 lines). NOTE the UPDATED anchors below.\n\nsrc/lib.rs\n```text\nFresh§after\n```".to_string(),
    );
    for message in [&mut read, &mut edit] {
        if let Message::ToolResult(result) = message {
            write_canonical_tool_metadata(&mut result.details, 0, "round-1");
        }
    }

    for results in [
        vec![read.clone(), edit.clone()],
        vec![edit.clone(), read.clone()],
    ] {
        let mut ledger = ContextLedger::default();
        ledger.ingest_visible_tool_result_round(&results, working_dir);

        let allowed = ledger
            .allowed_anchor_words("src/lib.rs", working_dir)
            .expect("the successful edit should authorize its visible anchors");
        assert_eq!(
            allowed,
            &std::collections::HashSet::from(["Fresh".to_string()])
        );
        assert!(!allowed.contains("Stale"));
        assert_eq!(ledger.visible_anchored_reads.len(), 1);
        assert_eq!(ledger.visible_anchored_reads[0].tool_call_id, "edit-1");

        let restored = ContextLedger::from_messages(&results, working_dir);
        let restored_allowed = restored
            .allowed_anchor_words("src/lib.rs", working_dir)
            .expect("rehydration should retain the successful edit's visible anchors");
        assert_eq!(
            restored_allowed,
            &std::collections::HashSet::from(["Fresh".to_string()])
        );
        assert!(!restored_allowed.contains("Stale"));
    }
}

#[test]
fn newest_result_wins_for_normalized_path_aliases() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let src = temp.path().join("src");
    std::fs::create_dir(&src).expect("src dir should be created");
    let file = src.join("lib.rs");
    std::fs::write(&file, "new\n").expect("fixture should be written");
    let messages = vec![
        tool_call_message("read-old", cersei_tools::tool_names::READ_FILE),
        full_read_message(
            "read-old",
            file.to_string_lossy().as_ref(),
            true,
            "Old§old".to_string(),
        ),
        tool_call_message("read-new", cersei_tools::tool_names::READ_FILE),
        full_read_message("read-new", "src/lib.rs", true, "New§new".to_string()),
    ];

    let ledger = ContextLedger::from_messages(&messages, temp.path());
    let allowed = ledger
        .allowed_anchor_words(file.to_string_lossy().as_ref(), temp.path())
        .expect("newest path alias should have authority");
    assert_eq!(
        allowed,
        &std::collections::HashSet::from(["New".to_string()])
    );
    assert_eq!(ledger.visible_anchored_reads.len(), 1);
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

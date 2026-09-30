use super::visibility::sha256_hex;
use super::*;
use crate::Agent;
use async_trait::async_trait;
use mimir_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};
use mimir_tools::{FileChangeFile, FileChangeProfile, FileChangeStatus, ToolOutputProfile};
use mimir_types::{ContentBlock, Message};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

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
    async fn complete(&self, _: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        unreachable!("context tests never call the provider")
    }
}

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
        complete: None,
        path: "src/lib.rs".to_string(),
        status: FileChangeStatus::Updated,
        additions: 1,
        deletions: 1,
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
    assert!(!visibility.anchors_available);
    assert_eq!(
        visibility.visible_fingerprint,
        Some(sha256_hex(b"plain shell output"))
    );
}

#[test]
fn file_change_results_persist_visible_anchor_spans() {
    let mut details = file_change_details();
    let token = mimir_tools::line_anchors::anchor_words()[0];
    let content =
        format!("Applied 1/1 edit(s) (+1, -1 lines).\n\nsrc/lib.rs\n```text\n{token}§new\n```");
    write_context_visibility_for_result(&mut details, &content);
    let visibility = context_visibility_from_details(&details).unwrap();
    assert_eq!(visibility.state, ContextVisibilityState::Full);
    assert!(visibility.anchors_available);
    assert_eq!(visibility.source_spans.len(), 1);
    assert_eq!(visibility.source_spans[0].path, "src/lib.rs");
    assert!(visibility.source_spans[0].anchors_available);
}

#[test]
fn compacted_file_change_results_persist_hidden_context_visibility() {
    let mut details = file_change_details();
    write_context_visibility_for_result(&mut details, "File changes compacted: src/lib.rs.");
    let visibility = context_visibility_from_details(&details).unwrap();
    assert_eq!(visibility.state, ContextVisibilityState::Hidden);
    assert!(visibility.source_spans.is_empty());
    assert!(!visibility.anchors_available);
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
            writeln!(text, "Anchor§line {line}").unwrap();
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
fn corrupt_history_is_repaired_before_provider_request() {
    let framed = ContextManager::frame_messages(vec![
        Message::tool_result("orphan", "shell", "orphaned", false),
        tool_call_message("missing", "shell"),
    ]);
    assert!(
        framed
            .iter()
            .filter_map(Message::as_tool_result)
            .all(|result| result.tool_call_id != "orphan")
    );
    let repaired = framed
        .iter()
        .filter_map(Message::as_tool_result)
        .find(|result| result.tool_call_id == "missing")
        .unwrap();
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
        .unwrap();
    let selection = crate::turn_mode::default_selection_for_session_mode(agent.mode())
        .resolve(crate::turn_mode::ModeSelectionOrigin::Default)
        .unwrap();
    ContextManager::new(&agent)
        .build_request(&[], selection, None, &crate::ExecutionController::new(None))
        .unwrap();
    assert_eq!(cache_policy_calls.load(Ordering::Relaxed), 1);
}

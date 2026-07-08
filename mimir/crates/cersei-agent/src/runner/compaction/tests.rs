use super::*;
use async_trait::async_trait;
use cersei_memory::{
    InMemorySessionStore, ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry,
    SessionAppendItem, SessionAppendParent, SessionAppendResult, SessionCheckpointResult,
    SessionCompaction, SessionFileContextRecord, SessionLeafTarget, SessionStore,
};
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_types::{SessionInfo, StopReason, StreamEvent, Usage};
use std::{
    future::pending,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

const STREAM_EVENT_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Clone)]
struct CompactingProvider {
    context_window: u64,
    fail_summary: bool,
    summary_calls: Arc<AtomicUsize>,
    context_models: Arc<Mutex<Vec<String>>>,
    summary_requests: Arc<Mutex<Vec<String>>>,
}

#[derive(Clone)]
struct PendingCompactingProvider {
    context_window: u64,
    summary_calls: Arc<AtomicUsize>,
}

#[derive(Clone)]
struct HangingAppendMemory {
    inner: InMemorySessionStore,
    append_calls: Arc<AtomicUsize>,
}

impl PendingCompactingProvider {
    fn new(context_window: u64) -> Self {
        Self {
            context_window,
            summary_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn summary_calls(&self) -> usize {
        self.summary_calls.load(Ordering::SeqCst)
    }
}

async fn next_stream_event(stream: &mut crate::AgentStream, context: &str) -> SessionEvent {
    tokio::time::timeout(STREAM_EVENT_TIMEOUT, stream.next())
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {context}"))
        .unwrap_or_else(|| panic!("stream ended before {context}"))
}

async fn wait_for_stream_event(
    stream: &mut crate::AgentStream,
    context: &str,
    mut matches_event: impl FnMut(&SessionEvent) -> bool,
) -> SessionEvent {
    loop {
        let event = next_stream_event(stream, context).await;
        if matches_event(&event) {
            return event;
        }
        if matches!(
            event,
            SessionEvent::Run(
                crate::events::RunEvent::Complete(_) | crate::events::RunEvent::Error(_)
            )
        ) {
            panic!("stream completed before {context}: {event:?}");
        }
    }
}

async fn wait_for_stream_completion(
    stream: &mut crate::AgentStream,
    context: &str,
) -> crate::AgentOutput {
    loop {
        match next_stream_event(stream, context).await {
            SessionEvent::Run(crate::events::RunEvent::Complete(output)) => return *output,
            SessionEvent::Run(crate::events::RunEvent::Error(message)) => {
                panic!("stream errored before {context}: {message}");
            }
            _ => {}
        }
    }
}

async fn wait_for_hanging_append(memory: &HangingAppendMemory) {
    for _ in 0..20 {
        if memory.append_calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(memory.append_calls(), 1);
}

impl HangingAppendMemory {
    fn new() -> Self {
        Self {
            inner: InMemorySessionStore::new(),
            append_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn append_calls(&self) -> usize {
        self.append_calls.load(Ordering::SeqCst)
    }
}

async fn manual_compaction_with_hanging_append(
    session_id: &str,
) -> (Arc<Agent>, HangingAppendMemory) {
    let memory = HangingAppendMemory::new();
    memory
        .checkpoint(session_id, &compactable_messages(20), &[])
        .await
        .expect("history should checkpoint");
    let provider = CompactingProvider::summary(10_000);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact_threshold(0.1)
            .auto_compact(false)
            .memory(memory.clone())
            .session_id(session_id)
            .build_sync()
            .expect("agent should build"),
    );
    (agent, memory)
}

#[async_trait]
impl SessionStore for HangingAppendMemory {
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        self.inner
            .checkpoint(session_id, messages, file_contexts)
            .await
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.inner.load(session_id).await
    }

    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult {
        if entries
            .iter()
            .any(|entry| matches!(entry, SessionAppendItem::Compaction(_)))
        {
            self.append_calls.fetch_add(1, Ordering::SeqCst);
            return pending().await;
        }
        self.inner.append_entries(session_id, parent, entries).await
    }

    async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.inner.active_leaf_target(session_id).await
    }

    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        self.inner.set_active_leaf_target(session_id, target).await
    }

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<cersei_memory::SessionTreeSnapshot>> {
        self.inner.tree_snapshot(session_id, active_leaf).await
    }

    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<cersei_memory::SessionProjectionSnapshot>> {
        self.inner.project_session(session_id, active_leaf).await
    }

    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<cersei_memory::SessionBranchSummary>,
    ) -> Result<cersei_memory::SessionMoveOutcome> {
        self.inner
            .move_active_leaf(session_id, new_leaf, summary)
            .await
    }

    async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> Result<cersei_memory::SessionSelection> {
        self.inner
            .resolve_session_selection(session_id, selected_entry_id)
            .await
    }

    async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        self.inner
            .abandoned_branch_messages(session_id, from_leaf_id, to_target)
            .await
    }

    async fn sessions(&self) -> Result<Vec<SessionInfo>> {
        self.inner.sessions().await
    }

    async fn delete(&self, session_id: &str) -> Result<()> {
        self.inner.delete(session_id).await
    }
}

impl CompactingProvider {
    fn summary(context_window: u64) -> Self {
        Self {
            context_window,
            fail_summary: false,
            summary_calls: Arc::new(AtomicUsize::new(0)),
            context_models: Arc::new(Mutex::new(Vec::new())),
            summary_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn failing(context_window: u64) -> Self {
        Self {
            fail_summary: true,
            ..Self::summary(context_window)
        }
    }

    fn summary_calls(&self) -> usize {
        self.summary_calls.load(Ordering::SeqCst)
    }

    fn context_models(&self) -> Vec<String> {
        self.context_models
            .lock()
            .expect("context model capture mutex should not be poisoned")
            .clone()
    }

    fn summary_requests(&self) -> Vec<String> {
        self.summary_requests
            .lock()
            .expect("summary request capture mutex should not be poisoned")
            .clone()
    }
}

#[async_trait]
impl Provider for CompactingProvider {
    fn name(&self) -> &'static str {
        "compacting"
    }

    fn context_window(&self, model: &str) -> u64 {
        self.context_models
            .lock()
            .expect("context model capture mutex should not be poisoned")
            .push(model.to_string());
        self.context_window
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(&self, request: CompletionRequest) -> cersei_types::Result<CompletionStream> {
        self.summary_calls.fetch_add(1, Ordering::SeqCst);
        self.summary_requests
            .lock()
            .expect("summary request capture mutex should not be poisoned")
            .push(request.messages[0].display_text());
        if self.fail_summary {
            return Err(cersei_types::CerseiError::Provider(
                "summary unavailable".to_string(),
            ));
        }
        Ok(summary_stream("Summary from the compaction model."))
    }
}

#[async_trait]
impl Provider for PendingCompactingProvider {
    fn name(&self) -> &'static str {
        "pending-compacting"
    }

    fn context_window(&self, _: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _request: CompletionRequest,
    ) -> cersei_types::Result<CompletionStream> {
        self.summary_calls.fetch_add(1, Ordering::SeqCst);
        pending().await
    }
}

#[derive(Clone)]
struct FailingOrderedMemory {
    inner: InMemorySessionStore,
}

impl FailingOrderedMemory {
    fn new() -> Self {
        Self {
            inner: InMemorySessionStore::new(),
        }
    }
}

#[async_trait]
impl SessionStore for FailingOrderedMemory {
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        self.inner
            .checkpoint(session_id, messages, file_contexts)
            .await
    }

    async fn load(&self, session_id: &str) -> cersei_types::Result<Vec<Message>> {
        self.inner.load(session_id).await
    }

    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult {
        if entries
            .iter()
            .any(|entry| matches!(entry, SessionAppendItem::Compaction(_)))
        {
            return Err(cersei_memory::SessionAppendError {
                appended_entries: 0,
                entry_ids: Vec::new(),
                source: cersei_types::CerseiError::Config(
                    "forced ordered compaction failure".to_string(),
                ),
            });
        }
        self.inner.append_entries(session_id, parent, entries).await
    }

    async fn active_leaf_target(
        &self,
        session_id: &str,
    ) -> cersei_types::Result<SessionLeafTarget> {
        self.inner.active_leaf_target(session_id).await
    }

    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> cersei_types::Result<()> {
        self.inner.set_active_leaf_target(session_id, target).await
    }

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> cersei_types::Result<Arc<cersei_memory::SessionTreeSnapshot>> {
        self.inner.tree_snapshot(session_id, active_leaf).await
    }

    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> cersei_types::Result<Arc<cersei_memory::SessionProjectionSnapshot>> {
        self.inner.project_session(session_id, active_leaf).await
    }

    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<cersei_memory::SessionBranchSummary>,
    ) -> cersei_types::Result<cersei_memory::SessionMoveOutcome> {
        self.inner
            .move_active_leaf(session_id, new_leaf, summary)
            .await
    }

    async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> cersei_types::Result<cersei_memory::SessionSelection> {
        self.inner
            .resolve_session_selection(session_id, selected_entry_id)
            .await
    }

    async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> cersei_types::Result<Vec<Message>> {
        self.inner
            .abandoned_branch_messages(session_id, from_leaf_id, to_target)
            .await
    }

    async fn sessions(&self) -> cersei_types::Result<Vec<SessionInfo>> {
        self.inner.sessions().await
    }

    async fn delete(&self, session_id: &str) -> cersei_types::Result<()> {
        self.inner.delete(session_id).await
    }
}

fn compactable_messages(count: usize) -> Vec<Message> {
    (0..count)
        .map(|index| {
            Message::user(format!(
                "message {index}: {}",
                "large context payload ".repeat(20)
            ))
        })
        .collect()
}

fn file_read_details(path: &str, start_line: u64, end_line: u64) -> serde_json::Value {
    let mut details = serde_json::Value::Null;
    cersei_tools::ToolOutputProfile::FileRead(cersei_tools::FileReadProfile {
        files: vec![cersei_tools::FileReadEntry {
            path: path.to_string(),
            include_anchors: false,
            file_hash: "file-hash".to_string(),
            start_line: Some(start_line),
            end_line: Some(end_line),
            total_lines: end_line,
            lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
            requested_start_line: Some(start_line),
            requested_end_line: Some(end_line),
            content_fingerprint: "file-fingerprint".to_string(),
        }],
        content_fingerprint: "result-fingerprint".to_string(),
    })
    .write_to_details(&mut details);
    details
}

fn summary_stream(summary: &'static str) -> CompletionStream {
    let (tx, rx) = tokio::sync::mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "summary-message".to_string(),
                model: "compacting".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: summary.to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::EndTurn),
                usage: Some(Usage::default()),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

async fn compact_events(agent: &Agent) -> Vec<SessionEvent> {
    let (analysis, message_count) = {
        let messages = agent.conversation.messages.lock();
        (
            ContextAnalysis {
                total_tokens: compact::estimate_messages_tokens(&messages),
                conversation_history_tokens: compact::estimate_messages_tokens(&messages),
                ..Default::default()
            },
            messages.len(),
        )
    };
    compact_events_for_analysis(agent, analysis, message_count).await
}

async fn compact_events_for_analysis(
    agent: &Agent,
    analysis: ContextAnalysis,
    message_count: usize,
) -> Vec<SessionEvent> {
    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(16);
    if let Some(pending) = preflight_compact_if_needed(
        agent,
        &event_tx,
        2,
        ContextCompactionRequest::new(
            agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"),
            &analysis,
            message_count,
            None,
        ),
    )
    .await
    .unwrap()
    {
        let after_analysis = {
            let messages = agent.conversation.messages.lock();
            ContextAnalysis {
                total_tokens: compact::estimate_messages_tokens(&messages),
                conversation_history_tokens: compact::estimate_messages_tokens(&messages),
                ..Default::default()
            }
        };
        complete_preflight_compaction(
            agent,
            &event_tx,
            pending,
            &after_analysis,
            &tokio_util::sync::CancellationToken::new(),
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
    }
    drop(event_tx);

    let mut events = Vec::new();
    while let Some(event) = event_rx.recv().await {
        events.push(event);
    }
    events
}

fn completed_compaction(events: &[SessionEvent]) -> &ContextCompactionOutcome {
    events
        .iter()
        .find_map(|event| match event {
            SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)) => Some(outcome),
            _ => None,
        })
        .expect("compaction should complete")
}

async fn collect_agent_stream(mut stream: crate::AgentStream) -> Vec<SessionEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let done = matches!(
            event,
            SessionEvent::Run(
                crate::events::RunEvent::Complete(_) | crate::events::RunEvent::Error(_)
            )
        );
        events.push(event);
        if done {
            break;
        }
    }
    events
}

#[tokio::test]
async fn manual_compaction_runs_when_auto_compact_is_disabled() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact_threshold(0.1)
            .auto_compact(false)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream()).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 1);
    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Snapshot(snapshot))
                if snapshot.turn == 0 && snapshot.message_count == agent.messages().len()
        )
    }));
    assert!(matches!(
        events.last(),
        Some(SessionEvent::Run(crate::events::RunEvent::Complete(_)))
    ));
    assert!(
        !agent
            .messages()
            .iter()
            .any(|message| message.get_text() == Some("/compact"))
    );
}

#[tokio::test]
async fn manual_compaction_passes_custom_instructions_to_summary() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact_threshold(0.1)
            .auto_compact(false)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream_with_instructions(Some(
        "[CURRENT_PLAN_MODE_STATE]\n- State: submitted plan pending user review.".to_string(),
    )))
    .await;
    let completed = completed_compaction(&events);

    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert_eq!(captured.summary_calls(), 1);
    let requests = captured.summary_requests();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].contains("[CURRENT_PLAN_MODE_STATE]"));
    assert!(requests[0].contains("submitted plan pending user review"));
}

#[tokio::test]
async fn manual_compaction_loads_persisted_history_and_persists_compaction() {
    let memory = InMemorySessionStore::new();
    let memory_handle = memory.clone();
    memory
        .checkpoint("manual-load", &compactable_messages(20), &[])
        .await
        .expect("history should checkpoint");
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact_threshold(0.1)
            .auto_compact(false)
            .memory(memory)
            .session_id("manual-load")
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream()).await;
    let completed = completed_compaction(&events);
    let transcript = memory_handle
        .load_transcript("manual-load")
        .expect("transcript should load");
    let compaction_count = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .count();

    assert_eq!(captured.summary_calls(), 1);
    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert_eq!(compaction_count, 1);
    assert!(!agent.messages().is_empty());
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Lifecycle(_)))
    );
}

#[tokio::test]
async fn manual_compaction_cancel_during_summary_does_not_persist_compaction() {
    let memory = InMemorySessionStore::new();
    let memory_handle = memory.clone();
    memory
        .checkpoint("manual-cancel", &compactable_messages(20), &[])
        .await
        .expect("history should checkpoint");
    let provider = PendingCompactingProvider::new(10_000);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact_threshold(0.1)
            .auto_compact(false)
            .memory(memory)
            .session_id("manual-cancel")
            .build_sync()
            .expect("agent should build"),
    );
    let mut stream = agent.compact_stream();

    wait_for_stream_event(&mut stream, "manual compaction start", |event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::CompactionStarted(_))
        )
    })
    .await;
    for _ in 0..20 {
        if captured.summary_calls() > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(captured.summary_calls(), 1);
    stream.cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled compaction").await;
    assert_eq!(output.stop_reason, StopReason::Cancelled);

    let transcript = memory_handle
        .load_transcript("manual-cancel")
        .expect("transcript should load");
    let compaction_count = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .count();
    assert_eq!(compaction_count, 0);
}

#[tokio::test]
async fn manual_compaction_immediate_cancel_completes_cancelled() {
    let agent = Agent::builder()
        .provider(CompactingProvider::summary(10_000))
        .model("custom/tiny-context")
        .auto_compact(false)
        .build_sync()
        .expect("agent should build");
    let (event_tx, _event_rx) = tokio::sync::mpsc::channel(8);
    let (_control_tx, control_rx) = tokio::sync::mpsc::channel(1);
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();

    let output = crate::runner::compact_context_streaming(
        &agent,
        event_tx,
        control_rx,
        graceful_cancel,
        None,
    )
    .await
    .expect("graceful cancel should complete successfully");

    assert_eq!(output.stop_reason, StopReason::Cancelled);
}

#[tokio::test]
async fn manual_compaction_cancel_during_persistence_preserves_file_state() {
    let (agent, memory) = manual_compaction_with_hanging_append("manual-cancel-persist").await;
    let path = Path::new("tracked.rs");
    agent.runtime.tool_runtime.record_read_file_hash(
        "manual-cancel-persist",
        path,
        false,
        "hash-before",
    );
    let mut stream = agent.compact_stream();

    wait_for_hanging_append(&memory).await;
    stream.cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled compaction").await;
    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert_eq!(
        agent
            .runtime
            .tool_runtime
            .read_file_hash("manual-cancel-persist", path, false)
            .as_deref(),
        Some("hash-before")
    );
}

#[tokio::test]
async fn manual_compaction_hard_cancel_during_persistence_errors() {
    let session_id = "manual-hard-cancel-persist";
    let (agent, memory) = manual_compaction_with_hanging_append(session_id).await;
    let path = Path::new("tracked.rs");
    agent
        .runtime
        .tool_runtime
        .record_read_file_hash(session_id, path, false, "hash-before");
    let (event_tx, _event_rx) = tokio::sync::mpsc::channel(8);
    let (_control_tx, control_rx) = tokio::sync::mpsc::channel(1);
    let graceful_cancel = CancellationToken::new();
    let running_agent = Arc::clone(&agent);
    let running_graceful_cancel = graceful_cancel.clone();
    let run = tokio::spawn(async move {
        crate::runner::compact_context_streaming(
            &running_agent,
            event_tx,
            control_rx,
            running_graceful_cancel,
            None,
        )
        .await
    });

    wait_for_hanging_append(&memory).await;
    agent.cancel();
    graceful_cancel.cancel();

    let result = tokio::time::timeout(STREAM_EVENT_TIMEOUT, run)
        .await
        .expect("hard-cancelled compaction should finish")
        .expect("task should not panic");
    assert!(matches!(result, Err(CerseiError::Cancelled)));
    assert_eq!(
        agent
            .runtime
            .tool_runtime
            .read_file_hash(session_id, path, false)
            .as_deref(),
        Some("hash-before")
    );
}

#[tokio::test]
async fn manual_compaction_emits_compaction_snapshot_then_complete() {
    let agent = Arc::new(
        Agent::builder()
            .provider(CompactingProvider::summary(10_000))
            .model("custom/tiny-context")
            .auto_compact_threshold(0.1)
            .auto_compact(false)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream()).await;
    let started = events
        .iter()
        .position(|event| {
            matches!(
                event,
                SessionEvent::Context(ContextEvent::CompactionStarted(_))
            )
        })
        .expect("compaction should start");
    let completed = events
        .iter()
        .position(|event| {
            matches!(
                event,
                SessionEvent::Context(ContextEvent::CompactionCompleted(_))
            )
        })
        .expect("compaction should complete");
    let snapshot = events
        .iter()
        .position(|event| matches!(event, SessionEvent::Context(ContextEvent::Snapshot(_))))
        .expect("snapshot should emit");
    let run_complete = events
        .iter()
        .position(|event| {
            matches!(
                event,
                SessionEvent::Run(crate::events::RunEvent::Complete(_))
            )
        })
        .expect("run should complete");

    assert!(started < completed);
    assert!(completed < snapshot);
    assert!(snapshot < run_complete);
    assert!(!events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(
                crate::events::TurnEvent::ModelRequestStarted { .. }
                    | crate::events::TurnEvent::ModelResponseStarted { .. }
            )
        )
    }));
}

#[tokio::test]
async fn manual_compaction_no_safe_boundary_fails_without_mutation() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let original = vec![Message::user("active request ".repeat(200))];
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact_threshold(0.0)
            .auto_compact(false)
            .with_messages(original.clone())
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream()).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 0);
    assert_eq!(completed.status, ContextCompactionStatus::Failed);
    assert_eq!(
        completed.reason,
        Some(ContextCompactionReason::ActiveTurnOnly)
    );
    assert_eq!(agent.messages(), original);
}

#[tokio::test]
async fn manual_compaction_persists_summary_only_checkpoint_without_suffix() {
    let session_id = "manual-summary-only";
    let memory = InMemorySessionStore::new();
    let memory_handle = memory.clone();
    memory
        .checkpoint(
            session_id,
            &[
                Message::user("old request"),
                Message::assistant("old answer"),
            ],
            &[],
        )
        .await
        .expect("history should checkpoint");
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Compaction(SessionCompaction {
                summary: compact::format_compact_summary("previous summary"),
                first_kept_entry_id: None,
                tokens_before: 100,
                details: Some(SessionCompactionDetails {
                    status: Some(ContextCompactionStatus::Succeeded),
                    ..Default::default()
                }),
            })],
        )
        .await
        .expect("previous checkpoint should store");
    let mut messages = memory.load(session_id).await.unwrap();
    messages.push(Message::assistant("completed answer ".repeat(2_000)));
    memory
        .checkpoint(session_id, &messages, &[])
        .await
        .expect("completed segment should checkpoint after compaction");
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact(false)
            .memory(memory)
            .session_id(session_id)
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream()).await;
    let completed = completed_compaction(&events);
    let transcript = memory_handle
        .load_transcript(session_id)
        .expect("transcript should load");
    let latest = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .next_back()
        .expect("new compaction should persist");

    assert_eq!(captured.summary_calls(), 1);
    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert_eq!(completed.kept_message_count, 0);
    assert_eq!(latest.first_kept_entry_id, None);
    let restored = memory_handle.load(session_id).await.unwrap();
    assert_eq!(restored.len(), 1);
    assert!(
        restored[0]
            .display_text()
            .contains("[CONVERSATION_CHECKPOINT]")
    );
}

#[tokio::test]
async fn repeated_manual_compaction_skips_when_nothing_changed() {
    let session_id = "manual-nothing-new";
    let memory = InMemorySessionStore::new();
    memory
        .checkpoint(
            session_id,
            &[
                Message::user("old request"),
                Message::assistant("old answer"),
            ],
            &[],
        )
        .await
        .expect("history should checkpoint");
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Compaction(SessionCompaction {
                summary: compact::format_compact_summary("previous summary"),
                first_kept_entry_id: None,
                tokens_before: 100,
                details: Some(SessionCompactionDetails {
                    status: Some(ContextCompactionStatus::Succeeded),
                    ..Default::default()
                }),
            })],
        )
        .await
        .expect("previous checkpoint should store");
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .auto_compact(false)
            .memory(memory)
            .session_id(session_id)
            .build_sync()
            .expect("agent should build"),
    );

    let events = collect_agent_stream(agent.compact_stream()).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 0);
    assert_eq!(completed.status, ContextCompactionStatus::Failed);
    assert_eq!(completed.reason, Some(ContextCompactionReason::NothingNew));
}

#[tokio::test]
async fn preflight_compaction_emits_llm_summary_events() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/tiny-context")
        .auto_compact_threshold(0.1)
        .working_dir(temp.path())
        .with_messages(compactable_messages(20))
        .build_sync()
        .expect("agent should build");
    let file = temp.path().join("src/lib.rs");
    std::fs::create_dir_all(file.parent().expect("file should have parent"))
        .expect("fixture directory should be created");
    std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");
    let split = cersei_tools::line_anchors::split_file_text("fn main() {}\n");
    agent
        .runtime
        .tool_runtime
        .reconcile_line_anchors(agent.session_id(), &file, &split.lines)
        .expect("anchors should reconcile before compaction");
    let file_hash = cersei_tools::line_anchors::content_hash_hex("fn main() {}\n");
    agent.runtime.tool_runtime.record_read_file_hash(
        agent.session_id(),
        &file,
        false,
        file_hash.clone(),
    );
    assert_eq!(
        agent
            .runtime
            .tool_runtime
            .read_file_hash(agent.session_id(), &file, false),
        Some(file_hash)
    );

    let events = compact_events(&agent).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 1);
    assert_eq!(captured.context_models(), ["custom/tiny-context"]);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::CompactionStarted(start))
                if start.turn == 2 && start.tokens_before > 0 && start.messages_before == 20
        )
    }));
    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert_eq!(
        completed.strategy,
        Some(ContextCompactionStrategy::LlmSummary)
    );
    assert!(completed.summary.contains("History processor:"));
    assert!(
        completed
            .summary
            .contains("Summary from the compaction model.")
    );
    assert!(completed.tokens_after < completed.tokens_before);
    assert_eq!(agent.messages().len(), completed.messages_after);
    assert!(
        !agent
            .runtime
            .tool_runtime
            .has_line_anchor_state(agent.session_id(), &file)
    );
    assert!(
        agent
            .runtime
            .tool_runtime
            .read_file_hash(agent.session_id(), &file, false)
            .is_none()
    );
}

#[tokio::test]
async fn preflight_compaction_appends_persisted_compaction_entry() {
    let memory = InMemorySessionStore::new();
    let memory_handle = memory.clone();
    let messages = compactable_messages(20);
    memory
        .checkpoint("persist-normal", &messages, &[])
        .await
        .expect("test setup should seed persisted history");
    let agent = Agent::builder()
        .provider(CompactingProvider::summary(10_000))
        .model("custom/tiny-context")
        .auto_compact_threshold(0.1)
        .memory(memory)
        .session_id("persist-normal")
        .with_messages(messages)
        .build_sync()
        .expect("agent should build");

    let events = compact_events(&agent).await;
    let completed = completed_compaction(&events);
    let transcript = memory_handle
        .load_transcript("persist-normal")
        .expect("typed transcript should be persisted");
    let persisted = transcript
        .entries
        .iter()
        .find_map(cersei_memory::SessionEntry::compaction)
        .expect("compaction entry should be appended");
    let projected = transcript
        .active_projection(&cersei_memory::SessionLeafTarget::Default)
        .expect("typed transcript should project");

    assert_eq!(persisted.summary, completed.summary);
    assert!(persisted.first_kept_entry_id.is_some());
    assert_eq!(projected.len(), completed.messages_after);
    assert_eq!(persisted.tokens_before, completed.tokens_before);
    assert_eq!(
        persisted.details.and_then(|details| details.strategy),
        Some(ContextCompactionStrategy::LlmSummary)
    );
}

#[tokio::test]
async fn repeated_compaction_persists_merged_file_operations() {
    let memory = InMemorySessionStore::new();
    let memory_handle = memory.clone();
    let session_id = "persist-repeated-ledger";
    memory
        .checkpoint(
            session_id,
            &[
                Message::user("old request"),
                Message::assistant("kept answer"),
            ],
            &[],
        )
        .await
        .unwrap();
    let kept_id = memory
        .load_transcript(session_id)
        .unwrap()
        .entries
        .last()
        .map(cersei_memory::SessionEntry::id)
        .unwrap()
        .to_string();
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Compaction(SessionCompaction {
                summary: "previous summary".to_string(),
                first_kept_entry_id: Some(kept_id),
                tokens_before: 100,
                details: Some(SessionCompactionDetails {
                    read_files: vec!["crates/old.rs:1-2".to_string()],
                    ..Default::default()
                }),
            })],
        )
        .await
        .unwrap();
    let mut messages = memory.load(session_id).await.unwrap();
    let new_tool_result = Message::tool_result_with_details(
        "new_read",
        cersei_tools::tool_names::READ_FILE,
        cersei_types::ToolResultContent::Text("new source lines ".repeat(2_000)),
        false,
        file_read_details("crates/new.rs", 10, 20),
    );
    let new_user = Message::user("latest request");
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(new_tool_result.clone()),
                SessionAppendItem::Message(new_user.clone()),
            ],
        )
        .await
        .expect("test setup should persist latest turn");
    messages.push(new_tool_result);
    messages.push(new_user);
    let agent = Agent::builder()
        .provider(CompactingProvider::summary(10_000))
        .model("custom/tiny-context")
        .auto_compact_threshold(0.1)
        .memory(memory)
        .session_id(session_id)
        .with_messages(messages)
        .build_sync()
        .expect("agent should build");

    let events = compact_events(&agent).await;
    let completed = completed_compaction(&events);
    let transcript = memory_handle
        .load_transcript(session_id)
        .expect("typed transcript should be persisted");
    let persisted = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .next_back()
        .expect("second compaction entry should be appended");
    let details = persisted
        .details
        .expect("merged file operations should be persisted");

    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert!(
        details
            .read_files
            .contains(&"crates/old.rs:1-2".to_string())
    );
    assert!(
        details
            .read_files
            .contains(&"crates/new.rs:10-20".to_string())
    );
    assert!(completed.summary.contains("- Read: crates/old.rs:1-2"));
    assert!(completed.summary.contains("- Read: crates/new.rs:10-20"));
}

#[tokio::test]
async fn preflight_compaction_surfaces_ordered_persistence_failure() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let memory = FailingOrderedMemory::new();
    let messages = compactable_messages(20);
    memory
        .inner
        .checkpoint("failing-ordered", &messages, &[])
        .await
        .expect("test setup should seed persisted history");
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/tiny-context")
        .auto_compact_threshold(0.1)
        .memory(memory)
        .session_id("failing-ordered")
        .with_messages(messages)
        .build_sync()
        .expect("agent should build");

    let (event_tx, _event_rx) = tokio::sync::mpsc::channel(16);
    let analysis = {
        let messages = agent.conversation.messages.lock();
        ContextAnalysis {
            total_tokens: compact::estimate_messages_tokens(&messages),
            conversation_history_tokens: compact::estimate_messages_tokens(&messages),
            ..Default::default()
        }
    };
    let pending = preflight_compact_if_needed(
        &agent,
        &event_tx,
        2,
        ContextCompactionRequest::new(
            agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"),
            &analysis,
            agent.messages().len(),
            None,
        ),
    )
    .await
    .expect("compaction preflight should build pending compaction")
    .expect("compaction should be pending");
    let after_analysis = {
        let messages = agent.conversation.messages.lock();
        ContextAnalysis {
            total_tokens: compact::estimate_messages_tokens(&messages),
            conversation_history_tokens: compact::estimate_messages_tokens(&messages),
            ..Default::default()
        }
    };

    let error = complete_preflight_compaction(
        &agent,
        &event_tx,
        pending,
        &after_analysis,
        &tokio_util::sync::CancellationToken::new(),
        &tokio_util::sync::CancellationToken::new(),
    )
    .await
    .expect_err("ordered persistence failure should surface");

    assert_eq!(captured.summary_calls(), 1);
    assert!(
        matches!(error, CerseiError::Config(message) if message == "forced ordered compaction failure")
    );
}

#[tokio::test]
async fn preflight_compaction_reports_summary_failure_without_mutation() {
    let provider = CompactingProvider::failing(10_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/tiny-context")
        .auto_compact_threshold(0.1)
        .with_messages(compactable_messages(20))
        .build_sync()
        .expect("agent should build");

    let events = compact_events(&agent).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 1);
    assert_eq!(completed.status, ContextCompactionStatus::Failed);
    assert_eq!(
        completed.reason,
        Some(ContextCompactionReason::SummaryModelFailed)
    );
    assert_eq!(completed.strategy, None);
    assert_eq!(completed.messages_after, 20);
    assert!(completed.summary.contains("summary model failed"));

    assert!(completed.summary.contains("summary unavailable"));
    assert_eq!(agent.conversation.messages.lock().len(), 20);
}

#[tokio::test]
async fn preflight_compaction_reports_static_overhead_failure() {
    let provider = CompactingProvider::summary(100);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/tiny-context")
        .auto_compact_threshold(0.1)
        .with_messages(vec![Message::user("active request")])
        .build_sync()
        .expect("agent should build");
    let analysis = ContextAnalysis {
        system_prompt_tokens: 60,
        tool_definitions_tokens: 40,
        total_tokens: 125,
        ..Default::default()
    };

    let events = compact_events_for_analysis(&agent, analysis, 1).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 0);
    assert_eq!(completed.status, ContextCompactionStatus::Failed);
    assert_eq!(
        completed.reason,
        Some(ContextCompactionReason::StaticOverheadExceedsContextWindow)
    );
    assert_eq!(completed.tokens_before, completed.tokens_after);
}

#[tokio::test]
async fn preflight_compaction_reports_no_safe_boundary_for_single_active_turn() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/tiny-context")
        .auto_compact_threshold(0.0)
        .with_messages(vec![Message::user("active request ".repeat(200))])
        .build_sync()
        .expect("agent should build");

    let events = compact_events(&agent).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 0);
    assert_eq!(completed.status, ContextCompactionStatus::Failed);
    assert_eq!(
        completed.reason,
        Some(ContextCompactionReason::ActiveTurnOnly)
    );
    assert_eq!(agent.messages().len(), 1);
}

#[tokio::test]
async fn preflight_compaction_replaces_history_with_checkpoint() {
    let provider = CompactingProvider::summary(10_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/tiny-context")
        .auto_compact_threshold(0.0)
        .with_messages(vec![
            Message::user("old context ".repeat(1_000)),
            Message::user("active request"),
        ])
        .build_sync()
        .expect("agent should build");

    let events = compact_events(&agent).await;
    let completed = completed_compaction(&events);

    assert_eq!(captured.summary_calls(), 1);
    assert_eq!(completed.messages_before, 2);
    assert_eq!(completed.messages_after, 2);
    assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
    assert!(
        agent.messages()[0]
            .display_text()
            .contains("[CONVERSATION_CHECKPOINT]")
    );
    assert_eq!(agent.messages()[1].display_text(), "active request");
}

#[test]
fn projected_compaction_context_keeps_pending_user_by_entry_id() {
    let previous_summary = compact::format_compact_summary("previous summary");
    let projected = vec![
        ProjectedSessionEntry::Compaction(ProjectedCompaction {
            entry_id: "cmp-1".to_string(),
            compaction: SessionCompaction {
                summary: previous_summary.clone(),
                first_kept_entry_id: None,
                tokens_before: 100,
                details: Some(SessionCompactionDetails {
                    read_files: vec!["src/lib.rs".to_string()],
                    modified_files: vec!["src/main.rs".to_string()],
                    ..SessionCompactionDetails::default()
                }),
            },
        }),
        ProjectedSessionEntry::Message(ProjectedMessage {
            entry_id: "assistant-1".to_string(),
            message: Message::assistant("completed work ".repeat(200)),
        }),
        ProjectedSessionEntry::Message(ProjectedMessage {
            entry_id: "user-2".to_string(),
            message: Message::user("active request"),
        }),
    ];

    let context = compact_context_from_projected_entries(&projected, 8, None);

    assert_eq!(context.compact_start, 1);
    assert_eq!(context.kept_start, Some(2));
    assert_eq!(context.first_kept_entry_id.as_deref(), Some("user-2"));
    assert_eq!(
        context.previous_summary.as_deref(),
        Some(previous_summary.as_str())
    );
    assert_eq!(context.previous_file_operations.read_files, ["src/lib.rs"]);
    assert_eq!(
        context.previous_file_operations.modified_files,
        ["src/main.rs"]
    );
}

#[test]
fn projected_compaction_context_uses_summary_only_for_completed_tail() {
    let projected = vec![ProjectedSessionEntry::Message(ProjectedMessage {
        entry_id: "assistant-1".to_string(),
        message: Message::assistant("completed work"),
    })];

    let context = compact_context_from_projected_entries(&projected, 8, None);

    assert_eq!(context.compact_start, 0);
    assert_eq!(context.kept_start, None);
    assert_eq!(context.first_kept_entry_id, None);
}

#[test]
fn compaction_status_reports_any_reduction_as_success() {
    let pending = PendingContextCompaction {
        turn: 1,
        tokens_before: 1_000,
        messages_before: 10,
        messages_after: 4,
        context_window: 500,
        strategy: Some(ContextCompactionStrategy::LlmSummary),
        summary: String::new(),
        kept_message_count: 0,
        kept_token_estimate: 0,

        decision: CompactionDecision::default(),
        file_operations: compact::FileOperations::default(),
        original_messages: Vec::new(),
        before_breakdown: ContextTokenBreakdown::default(),
    };

    let (status, reason) = compaction_status_and_reason(&pending, 450);

    assert_eq!(status, ContextCompactionStatus::Succeeded);
    assert_eq!(reason, None);
}

#[test]
fn compaction_status_allows_large_kept_suffix_when_tokens_decrease() {
    let pending = PendingContextCompaction {
        turn: 1,
        tokens_before: 1_000,
        messages_before: 10,
        messages_after: 4,
        context_window: 500,
        strategy: Some(ContextCompactionStrategy::LlmSummary),
        summary: String::new(),
        kept_message_count: 3,
        kept_token_estimate: 450,

        decision: CompactionDecision::default(),
        file_operations: compact::FileOperations::default(),
        original_messages: Vec::new(),
        before_breakdown: ContextTokenBreakdown::default(),
    };

    let (status, reason) = compaction_status_and_reason(&pending, 450);

    assert_eq!(status, ContextCompactionStatus::Succeeded);
    assert_eq!(reason, None);
}

#[test]
fn compaction_status_reports_no_reduction_as_ineffective() {
    let pending = PendingContextCompaction {
        turn: 1,
        tokens_before: 1_000,
        messages_before: 10,
        messages_after: 10,
        context_window: 500,
        strategy: Some(ContextCompactionStrategy::LlmSummary),
        summary: String::new(),
        kept_message_count: 3,
        kept_token_estimate: 450,

        decision: CompactionDecision::default(),
        file_operations: compact::FileOperations::default(),
        original_messages: Vec::new(),
        before_breakdown: ContextTokenBreakdown::default(),
    };

    let (status, reason) = compaction_status_and_reason(&pending, 1_000);

    assert_eq!(status, ContextCompactionStatus::Ineffective);
    assert_eq!(reason, Some(ContextCompactionReason::NoTokenSavings));
}

#[tokio::test]
async fn no_reduction_restores_messages_and_does_not_persist_compaction() {
    let original_messages = compactable_messages(3);
    let memory = InMemorySessionStore::new();
    let memory_handle = memory.clone();
    memory
        .checkpoint("no-reduction", &original_messages, &[])
        .await
        .expect("history should checkpoint");
    let agent = Agent::builder()
        .provider(CompactingProvider::summary(10_000))
        .model("custom/tiny-context")
        .memory(memory)
        .session_id("no-reduction")
        .with_messages(vec![
            Message::user("checkpoint summary"),
            Message::user("kept request"),
        ])
        .build_sync()
        .expect("agent should build");
    let pending = PendingContextCompaction {
        turn: 1,
        tokens_before: 1_000,
        messages_before: original_messages.len(),
        messages_after: 2,
        context_window: 10_000,
        strategy: Some(ContextCompactionStrategy::LlmSummary),
        summary: "summary".to_string(),
        kept_message_count: 1,
        kept_token_estimate: 10,

        decision: CompactionDecision::default(),
        file_operations: compact::FileOperations::default(),
        original_messages: original_messages.clone(),
        before_breakdown: ContextTokenBreakdown {
            total_tokens: 1_000,
            conversation_history_tokens: 1_000,
            ..Default::default()
        },
    };
    let after_analysis = ContextAnalysis {
        total_tokens: 1_000,
        conversation_history_tokens: 1_000,
        ..Default::default()
    };
    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);

    let succeeded = complete_preflight_compaction(
        &agent,
        &event_tx,
        pending,
        &after_analysis,
        &tokio_util::sync::CancellationToken::new(),
        &tokio_util::sync::CancellationToken::new(),
    )
    .await
    .expect("completion should not fail");
    drop(event_tx);
    let outcome = event_rx
        .recv()
        .await
        .and_then(|event| match event {
            SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)) => Some(outcome),
            _ => None,
        })
        .expect("completion outcome should emit");
    let transcript = memory_handle
        .load_transcript("no-reduction")
        .expect("typed transcript should load");
    let compaction_count = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .count();

    assert!(!succeeded);
    assert_eq!(outcome.status, ContextCompactionStatus::Ineffective);
    assert_eq!(
        outcome.reason,
        Some(ContextCompactionReason::NoTokenSavings)
    );
    assert_eq!(agent.messages(), original_messages);
    assert_eq!(compaction_count, 0);
}
#[test]
fn compaction_pressure_uses_fixed_reserve_without_eighty_five_percent_haircut() {
    let context_window = 262_144;
    let max_output_tokens = 131_072;
    let trigger_tokens = compaction_trigger_tokens(context_window, 1.0);

    assert_eq!(trigger_tokens, context_window);

    assert_eq!(compaction_trigger_tokens(context_window, 0.5), 131_072);
    assert_eq!(compaction_output_reserve_tokens(), 16_384);
    assert_eq!(compaction_pressure_tokens(131_072), 147_456);
    assert_eq!(
        request_pressure_tokens(131_072, max_output_tokens),
        context_window
    );
    assert_eq!(
        request_pressure_tokens(131_073, max_output_tokens),
        context_window + 1
    );
}

#[tokio::test]
async fn preflight_compaction_ignores_large_output_limit_before_threshold() {
    let context_window = 262_144;
    let provider = CompactingProvider::summary(context_window);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/near-window")
        .max_tokens(131_072)
        .auto_compact_threshold(1.0)
        .with_messages(compactable_messages(20))
        .build_sync()
        .expect("agent should build");
    let input_tokens = 141_846;
    let analysis = ContextAnalysis {
        total_tokens: input_tokens,
        active_input_tokens: input_tokens,
        conversation_history_tokens: input_tokens,
        ..Default::default()
    };

    let events = compact_events_for_analysis(&agent, analysis, agent.messages().len()).await;

    assert_eq!(captured.summary_calls(), 0);
    assert!(!events.iter().any(|event| matches!(
        event,
        SessionEvent::Context(ContextEvent::CompactionStarted(_))
    )));
}

#[tokio::test]
async fn preflight_compaction_starts_at_reserve_boundary() {
    let context_window = 262_144;
    let provider = CompactingProvider::summary(context_window);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/near-window")
        .max_tokens(131_072)
        .auto_compact_threshold(1.0)
        .with_messages(compactable_messages(20))
        .build_sync()
        .expect("agent should build");
    let trigger_tokens = compaction_trigger_tokens(context_window, 1.0);
    let pressure_tokens = trigger_tokens + 1;
    let output_reserve_tokens = compaction_output_reserve_tokens();
    let input_tokens = pressure_tokens.saturating_sub(output_reserve_tokens);
    assert!(input_tokens < context_window);
    let analysis = ContextAnalysis {
        total_tokens: input_tokens,
        active_input_tokens: input_tokens,
        active_output_tokens: output_reserve_tokens,
        conversation_history_tokens: input_tokens,
        ..Default::default()
    };

    let events = compact_events_for_analysis(&agent, analysis, agent.messages().len()).await;

    assert_eq!(captured.summary_calls(), 1);
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Context(ContextEvent::CompactionStarted(start))
            if start.tokens_before == input_tokens
    )));
}

#[test]
fn kept_suffix_budget_matches_default_recent_tokens_cap() {
    assert_eq!(kept_suffix_token_budget(200_000), 20_000);
}

#[tokio::test]
async fn preflight_compaction_uses_provider_context_window() {
    let provider = CompactingProvider::summary(u64::MAX);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .model("custom/huge-context")
        .auto_compact_threshold(0.1)
        .with_messages(compactable_messages(20))
        .build_sync()
        .expect("agent should build");

    let events = compact_events(&agent).await;

    assert_eq!(captured.context_models(), ["custom/huge-context"]);
    assert_eq!(captured.summary_calls(), 0);
    assert!(!events.iter().any(|event| matches!(
        event,
        SessionEvent::Context(
            ContextEvent::CompactionStarted(_) | ContextEvent::CompactionCompleted(_)
        )
    )));
}
